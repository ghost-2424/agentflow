"""Núcleo de AgentFlow: agentes, herramientas, memoria, proveedores y orquestador.

Todo usa solo la biblioteca estándar de Python.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

__all__ = [
    "Agent",
    "AgentFlowError",
    "Flow",
    "Memory",
    "MockProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "RunTrace",
    "StepTrace",
    "Tool",
]


class AgentFlowError(Exception):
    """Error general de AgentFlow (los mensajes están en español)."""


class ProviderError(AgentFlowError):
    """El proveedor del modelo falló (red, respuesta inválida, etc.)."""


# ---------------------------------------------------------------------------
# Memoria compartida
# ---------------------------------------------------------------------------
class Memory:
    """Memoria compartida de clave-valor que todos los agentes pueden leer y escribir."""

    def __init__(self, initial: Optional[Dict[str, Any]] = None) -> None:
        self._data: Dict[str, Any] = dict(initial or {})
        self.history: List[Dict[str, Any]] = []

    def set(self, key: str, value: Any, author: str = "") -> None:
        """Guarda un valor y anota quién lo escribió."""
        if not isinstance(key, str) or not key:
            raise AgentFlowError("La clave de memoria debe ser un texto no vacío.")
        self._data[key] = value
        self.history.append({"key": key, "value": value, "author": author})

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def has(self, key: str) -> bool:
        return key in self._data

    def delete(self, key: str) -> None:
        self._data.pop(key, None)

    def keys(self) -> List[str]:
        return list(self._data.keys())

    def to_dict(self) -> Dict[str, Any]:
        """Copia de la memoria como diccionario normal."""
        return dict(self._data)

    def clear(self) -> None:
        self._data.clear()
        self.history.clear()

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Memory({self._data!r})"

# ---------------------------------------------------------------------------
# Herramientas
# ---------------------------------------------------------------------------
class Tool:
    """Una herramienta que un agente puede usar (una función de Python con nombre).

    La función puede recibir (argumento) o (argumento, memoria).
    keywords son palabras que activan la herramienta cuando el modo es automático.
    """

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        description: str = "",
        keywords: Optional[Iterable[str]] = None,
    ) -> None:
        if not name or not isinstance(name, str):
            raise AgentFlowError("La herramienta necesita un nombre de texto.")
        if not callable(func):
            raise AgentFlowError(f"La herramienta '{name}' necesita una función.")
        self.name = name
        self.func = func
        self.description = description
        self.keywords = [str(k).lower() for k in (keywords or [])]

    def __call__(self, argument: str = "", memory: Optional[Memory] = None) -> Any:
        try:
            signature = inspect.signature(self.func)
            params = [
                p for p in signature.parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == p.VAR_POSITIONAL for p in signature.parameters.values())
            if len(params) >= 2 or has_varargs:
                return self.func(argument, memory)
            if len(params) == 0:
                return self.func()
            return self.func(argument)
        except AgentFlowError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentFlowError(f"La herramienta '{self.name}' falló: {exc}") from exc

    def __repr__(self) -> str:
        return f"Tool({self.name!r})"


def _tool_contar_palabras(texto: str) -> str:
    return f"{len(str(texto).split())} palabras"


def _tool_mayusculas(texto: str) -> str:
    return str(texto).upper()


def _tool_resumir(texto: str) -> str:
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+", str(texto)) if f.strip()]
    return frases[0] if frases else str(texto)


def _tool_buscar(texto: str, memory: Optional[Memory] = None) -> str:
    """Busca en la memoria compartida valores que contengan alguna palabra del texto."""
    if memory is None:
        return "Sin memoria para buscar."
    palabras = {p.lower().strip(".,;:!?¿¡") for p in str(texto).split() if len(p) > 3}
    encontrados = []
    for clave, valor in memory.to_dict().items():
        if clave == "input":
            continue
        contenido = f"{clave} {valor}".lower()
        if any(p in contenido for p in palabras):
            encontrados.append(f"{clave}: {valor}")
    return " | ".join(encontrados) if encontrados else "No se encontraron coincidencias en la memoria."


BUILTIN_TOOLS: Dict[str, Callable[[], Tool]] = {
    "contar_palabras": lambda: Tool(
        "contar_palabras", _tool_contar_palabras, "Cuenta las palabras del texto.", ["contar", "palabras", "cuántas"]
    ),
    "mayusculas": lambda: Tool("mayusculas", _tool_mayusculas, "Convierte el texto a mayúsculas.", ["mayúsculas"]),
    "resumir": lambda: Tool("resumir", _tool_resumir, "Devuelve la primera frase del texto.", ["resumir", "resumen"]),
    "buscar_memoria": lambda: Tool(
        "buscar_memoria", _tool_buscar, "Busca información relacionada en la memoria compartida.", ["buscar"]
    ),
}


# ---------------------------------------------------------------------------
# Agentes
# ---------------------------------------------------------------------------
@dataclass
class Agent:
    """Un agente: un nombre + rol + instrucciones + herramientas opcionales.

    - writes: clave de memoria donde se guarda su respuesta.
    - reads: claves de memoria que se le muestran como contexto.
    - retries: reintentos extra si el proveedor falla (con espera creciente).
    - backoff: segundos de espera base entre reintentos.
    - mock_response: plantilla de respuesta para el modo local. Admite
      {input}, {agent}, {role}, {memory.clave} y {tool.nombre}.
    - tool_mode: "auto", "always" o "never".
    """

    name: str
    role: str = ""
    instructions: str = ""
    tools: List[Union[str, Tool]] = field(default_factory=list)
    writes: Optional[str] = None
    reads: List[str] = field(default_factory=list)
    retries: int = 2
    backoff: float = 0.2
    mock_response: Optional[str] = None
    tool_mode: str = "auto"
    model: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise AgentFlowError("Cada agente necesita un nombre de texto, por ejemplo 'investigador'.")
        if not isinstance(self.retries, int) or isinstance(self.retries, bool) or self.retries < 0:
            raise AgentFlowError(f"El agente '{self.name}' tiene 'retries' inválido; usa un entero 0 o mayor.")
        if self.backoff < 0:
            raise AgentFlowError(f"El agente '{self.name}' tiene 'backoff' negativo; usa 0 o más.")
        if self.tool_mode not in ("auto", "always", "never"):
            raise AgentFlowError(
                f"El agente '{self.name}' tiene tool_mode '{self.tool_mode}'. Usa 'auto', 'always' o 'never'."
            )
        if isinstance(self.tools, str):
            self.tools = [self.tools]
        if isinstance(self.reads, str):
            self.reads = [self.reads]
        if not self.role:
            self.role = self.name.capitalize()


# ---------------------------------------------------------------------------
# Proveedores
# ---------------------------------------------------------------------------
class MockProvider:
    """Proveedor local, determinista y gratuito para practicar sin clave de API.

    Genera respuestas en español según el rol del agente y el texto recibido.
    Si el agente define mock_response, usa esa plantilla.
    """

    name = "mock"

    ROLE_TEMPLATES = [
        (("investig", "analiz", "research"),
         "Hallazgos sobre «{tema}»: 1) el tema se puede dividir en partes pequeñas; "
         "2) conviene apoyarse en ejemplos concretos; 3) hay que verificar cada dato antes de compartirlo."),
        (("estrateg", "plan", "strategy"),
         "Estrategia para «{tema}»: definir un objetivo claro, elegir un público concreto, "
         "preparar tres mensajes clave y medir resultados cada semana."),
        (("redact", "escrit", "writer", "copy"),
         "Borrador sobre «{tema}»: presentamos una propuesta clara, útil y fácil de entender, "
         "pensada para que cualquier persona pueda empezar hoy mismo."),
        (("editor", "revis", "review", "correct"),
         "Versión revisada sobre «{tema}»: texto claro, ordenado y sin repeticiones. "
         "Revisión aprobada con mejoras de estilo."),
        (("clasific", "triaje", "triage", "recep"),
         "Clasificación de «{tema}»: prioridad {categoria}."),
        (("soporte", "apoyo", "ayuda", "support"),
         "Respuesta de soporte sobre «{tema}»: gracias por escribirnos. Revisamos tu caso, "
         "te proponemos pasos sencillos y quedamos atentos si necesitas más ayuda."),
        (("resum", "sintet", "summar"),
         "Resumen de «{tema}»: idea principal, puntos importantes y conclusión en pocas líneas."),
        (("tecnic", "código", "codigo", "code", "program"),
         "Análisis técnico de «{tema}»: estructura entendible, posibles mejoras de legibilidad "
         "y pruebas recomendadas para evitar errores."),
    ]

    URGENT_WORDS = ("urgente", "error", "roto", "no funciona", "cobro", "cobraron", "bloquead", "caído", "caido")

    def __init__(self, latency: float = 0.0) -> None:
        # latency simula un pequeño tiempo de respuesta (segundos). Por defecto 0.
        self.latency = latency
        self.calls: List[Dict[str, str]] = []

    @staticmethod
    def _topic(text: str, limit: int = 80) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

    def complete(self, agent: Agent, prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        context = context or {}
        if self.latency:
            time.sleep(self.latency)
        self.calls.append({"agent": agent.name, "prompt": prompt})
        user_input = str(context.get("input", prompt))
        memory: Dict[str, Any] = dict(context.get("memory", {}))
        tools: Dict[str, Any] = dict(context.get("tools", {}))
        tema = self._topic(user_input)

        if agent.mock_response:
            return self._render(agent.mock_response, agent, user_input, memory, tools)

        role_text = f"{agent.name} {agent.role}".lower()
        categoria = "urgente" if any(w in user_input.lower() for w in self.URGENT_WORDS) else "normal"
        respuesta = None
        for keys, template in self.ROLE_TEMPLATES:
            if any(k in role_text for k in keys):
                respuesta = template.format(tema=tema, categoria=categoria)
                break
        if respuesta is None:
            respuesta = f"{agent.role} completó su tarea sobre «{tema}» y dejó su aporte para el siguiente agente."

        if memory:
            usados = ", ".join(sorted(memory.keys()))
            respuesta += f" (Usó la memoria compartida: {usados}.)"
        if tools:
            detalles = "; ".join(f"{k} → {v}" for k, v in tools.items())
            respuesta += f" Resultado de herramientas: {detalles}."
        return respuesta

    @staticmethod
    def _render(template: str, agent: Agent, user_input: str, memory: Dict[str, Any], tools: Dict[str, Any]) -> str:
        values: Dict[str, Any] = {"input": user_input, "agent": agent.name, "role": agent.role}
        for k, v in memory.items():
            values[f"memory.{k}"] = v
        for k, v in tools.items():
            values[f"tool.{k}"] = v

        def repl(match: "re.Match[str]") -> str:
            key = match.group(1).strip()
            return str(values.get(key, match.group(0)))

        return re.sub(r"\{([^{}]+)\}", repl, template)


class OpenAICompatibleProvider:
    """Adaptador HTTP para cualquier API compatible con OpenAI (usa urllib, sin dependencias).

    La clave se lee del parámetro api_key o de la variable de entorno OPENAI_API_KEY.
    """

    name = "openai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, agent: Agent, prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        if not self.api_key:
            raise ProviderError(
                "Falta la clave de API. Define OPENAI_API_KEY o usa el modo local gratuito (provider 'mock')."
            )
        system = agent.instructions or f"Eres {agent.role}. Responde en español de forma clara."
        if agent.role and agent.instructions:
            system = f"Tu rol: {agent.role}. {agent.instructions}"
        payload = {
            "model": agent.model or self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.3,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"El proveedor respondió con error HTTP {exc.code}.") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"No se pudo conectar con el proveedor: {exc.reason}") from exc
        except (ValueError, TimeoutError, OSError) as exc:
            raise ProviderError(f"Respuesta inválida del proveedor: {exc}") from exc
        try:
            return str(body["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("La respuesta del proveedor no tiene el formato esperado.") from exc


# ---------------------------------------------------------------------------
# Trazas
# ---------------------------------------------------------------------------
@dataclass
class StepTrace:
    """Registro de un paso ejecutado (agente o decisión de rama)."""

    index: int
    kind: str  # "agent" | "branch"
    name: str
    role: str = ""
    status: str = "ok"  # ok | error
    attempts: int = 1
    duration_ms: float = 0.0
    input: str = ""
    output: str = ""
    tools_used: List[Dict[str, Any]] = field(default_factory=list)
    memory_updates: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "name": self.name,
            "role": self.role,
            "status": self.status,
            "attempts": self.attempts,
            "duration_ms": round(self.duration_ms, 3),
            "input": self.input,
            "output": self.output,
            "tools_used": self.tools_used,
            "memory_updates": self.memory_updates,
            "error": self.error,
        }


@dataclass
class RunTrace:
    """Resultado completo de ejecutar un flujo: salida final, memoria y pasos."""

    flow: str
    input: str
    output: str = ""
    steps: List[StepTrace] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    provider: str = "mock"
    success: bool = True

    @property
    def agent_steps(self) -> List[StepTrace]:
        return [s for s in self.steps if s.kind == "agent"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flow": self.flow,
            "provider": self.provider,
            "input": self.input,
            "output": self.output,
            "success": self.success,
            "duration_ms": round(self.duration_ms, 3),
            "steps": [s.to_dict() for s in self.steps],
            "memory": self.memory,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def summary(self) -> str:
        """Resumen legible en español para la terminal."""
        lines = [f"Flujo: {self.flow}  (proveedor: {self.provider})", f"Entrada: {self.input}", ""]
        for step in self.steps:
            if step.kind == "branch":
                lines.append(f"  [{step.index}] Rama: {step.output}  ({step.duration_ms:.2f} ms)")
                continue
            marca = "OK" if step.status == "ok" else "ERROR"
            intentos = f", {step.attempts} intentos" if step.attempts > 1 else ""
            lines.append(f"  [{step.index}] {step.name} · {step.role} · {marca} · {step.duration_ms:.2f} ms{intentos}")
            for tool in step.tools_used:
                lines.append(f"       herramienta {tool['name']}: {tool['result']}")
            for key, value in step.memory_updates.items():
                lines.append(f"       memoria[{key}] = {value}")
            if step.error:
                lines.append(f"       error: {step.error}")
            else:
                lines.append(f"       → {step.output}")
        lines.append("")
        lines.append(f"Resultado final: {self.output}")
        lines.append(f"Tiempo total: {self.duration_ms:.2f} ms")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Flujo (orquestador)
# ---------------------------------------------------------------------------
Step = Union[str, Dict[str, Any]]


class Flow:
    """Orquestador declarativo de agentes, en secuencia o con ramas.

    Ejemplo::

        flujo = Flow("articulo")
        flujo.add_agent(Agent("investigador", role="Investigador", writes="notas"))
        flujo.add_agent(Agent("redactor", role="Redactor", reads=["notas"]))
        traza = flujo.run("energía solar")
    """

    def __init__(
        self,
        name: str = "flujo",
        provider: Optional[Any] = None,
        memory: Optional[Memory] = None,
        description: str = "",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.description = description
        self.provider = provider or MockProvider()
        self.memory = memory or Memory()
        self.agents: Dict[str, Agent] = {}
        self.tools: Dict[str, Tool] = {}
        self.steps: List[Step] = []
        self._sleep = sleep

    # -- construcción -------------------------------------------------------
    def add_agent(self, agent: Agent, append_step: bool = True) -> "Flow":
        """Registra un agente. Por defecto también lo añade al final de la secuencia."""
        if agent.name in self.agents:
            raise AgentFlowError(f"Ya existe un agente llamado '{agent.name}'.")
        self.agents[agent.name] = agent
        if append_step:
            self.steps.append(agent.name)
        return self

    def add_tool(self, tool: Tool) -> "Flow":
        self.tools[tool.name] = tool
        return self

    def branch(self, condition: Dict[str, Any], then: List[Step], otherwise: Optional[List[Step]] = None) -> "Flow":
        """Añade una rama: si se cumple la condición ejecuta then, si no otherwise."""
        self.steps.append({"branch": {"when": condition, "then": list(then), "else": list(otherwise or [])}})
        return self

    def set_steps(self, steps: List[Step]) -> "Flow":
        self.steps = list(steps)
        return self

    # -- herramientas -------------------------------------------------------
    def _resolve_tool(self, ref: Union[str, Tool]) -> Tool:
        if isinstance(ref, Tool):
            return ref
        if ref in self.tools:
            return self.tools[ref]
        if ref in BUILTIN_TOOLS:
            tool = BUILTIN_TOOLS[ref]()
            self.tools[ref] = tool
            return tool
        raise AgentFlowError(
            f"No existe la herramienta '{ref}'. Herramientas disponibles: "
            + ", ".join(sorted(set(self.tools) | set(BUILTIN_TOOLS)))
        )

    def _choose_tools(self, agent: Agent, text: str) -> List[Tool]:
        if agent.tool_mode == "never" or not agent.tools:
            return []
        tools = [self._resolve_tool(t) for t in agent.tools]
        if agent.tool_mode == "always":
            return tools
        lowered = text.lower()
        chosen = [t for t in tools if any(k in lowered for k in t.keywords)]
        # Si la herramienta no define palabras clave, se usa siempre.
        chosen += [t for t in tools if not t.keywords and t not in chosen]
        return chosen

    # -- condiciones --------------------------------------------------------
    def evaluate(self, condition: Dict[str, Any], user_input: str, last_output: str) -> bool:
        if not isinstance(condition, dict) or not condition:
            raise AgentFlowError(
                'La condición de una rama debe ser un objeto, por ejemplo {"input_contains": "urgente"}.'
            )
        if "all" in condition:
            return all(self.evaluate(c, user_input, last_output) for c in condition["all"])
        if "any" in condition:
            return any(self.evaluate(c, user_input, last_output) for c in condition["any"])
        if "not" in condition:
            return not self.evaluate(condition["not"], user_input, last_output)
        if "input_contains" in condition:
            return str(condition["input_contains"]).lower() in user_input.lower()
        if "output_contains" in condition:
            return str(condition["output_contains"]).lower() in last_output.lower()
        if "memory" in condition:
            key = condition["memory"]
            value = self.memory.get(key)
            if "exists" in condition:
                return self.memory.has(key) == bool(condition["exists"])
            if value is None:
                return "not_equals" in condition
            text = str(value).lower()
            if "equals" in condition:
                return text == str(condition["equals"]).lower()
            if "not_equals" in condition:
                return text != str(condition["not_equals"]).lower()
            if "contains" in condition:
                return str(condition["contains"]).lower() in text
            return bool(value)
        raise AgentFlowError(
            "Condición no reconocida. Usa 'memory', 'input_contains', 'output_contains', 'all', 'any' o 'not'."
        )

    @staticmethod
    def describe_condition(condition: Dict[str, Any]) -> str:
        if "input_contains" in condition:
            return f"la entrada contiene «{condition['input_contains']}»"
        if "output_contains" in condition:
            return f"la salida anterior contiene «{condition['output_contains']}»"
        if "memory" in condition:
            key = condition["memory"]
            for op, label in (("equals", "es igual a"), ("not_equals", "no es igual a"), ("contains", "contiene")):
                if op in condition:
                    return f"memoria[{key}] {label} «{condition[op]}»"
            if "exists" in condition:
                return f"memoria[{key}] {'existe' if condition['exists'] else 'no existe'}"
            return f"memoria[{key}] tiene valor"
        if "all" in condition:
            return " y ".join(Flow.describe_condition(c) for c in condition["all"])
        if "any" in condition:
            return " o ".join(Flow.describe_condition(c) for c in condition["any"])
        if "not" in condition:
            return "no (" + Flow.describe_condition(condition["not"]) + ")"
        return "condición"

    # -- ejecución ----------------------------------------------------------
    def _build_prompt(self, agent: Agent, user_input: str, previous: str, tool_results: Dict[str, Any]) -> str:
        parts = [f"Tarea del usuario: {user_input}"]
        if previous and previous != user_input:
            parts.append(f"Resultado del agente anterior: {previous}")
        for key in agent.reads:
            if self.memory.has(key):
                parts.append(f"Memoria[{key}]: {self.memory.get(key)}")
        if agent.instructions:
            parts.append(f"Instrucciones: {agent.instructions}")
        for name, result in tool_results.items():
            parts.append(f"Herramienta {name}: {result}")
        return "\n".join(parts)

    def _run_agent(self, agent: Agent, user_input: str, previous: str, index: int, trace: RunTrace) -> str:
        start = time.perf_counter()
        tool_results: Dict[str, Any] = {}
        tools_used: List[Dict[str, Any]] = []
        step = StepTrace(index=index, kind="agent", name=agent.name, role=agent.role)
        try:
            for tool in self._choose_tools(agent, f"{user_input} {previous}"):
                result = tool(previous or user_input, self.memory)
                tool_results[tool.name] = result
                tools_used.append({"name": tool.name, "result": result})
            prompt = self._build_prompt(agent, user_input, previous, tool_results)
            step.input = prompt
            context = {
                "input": user_input,
                "previous": previous,
                "memory": {k: self.memory.get(k) for k in (agent.reads or self.memory.keys()) if self.memory.has(k)},
                "tools": tool_results,
            }
            attempts = 0
            last_error: Optional[Exception] = None
            output: Optional[str] = None
            while attempts <= agent.retries:
                attempts += 1
                try:
                    output = self.provider.complete(agent, prompt, context)
                    if output is None:
                        raise ProviderError("El proveedor devolvió una respuesta vacía.")
                    last_error = None
                    break
                except Exception as exc:  # noqa: BLE001 - reintentamos cualquier fallo del proveedor
                    last_error = exc
                    if attempts <= agent.retries:
                        self._sleep(agent.backoff * (2 ** (attempts - 1)))
            step.attempts = attempts
            if last_error is not None:
                raise AgentFlowError(
                    f"El agente '{agent.name}' falló después de {attempts} intento(s): {last_error}"
                ) from last_error
            output = str(output)
            step.output = output
            step.tools_used = tools_used
            if agent.writes:
                self.memory.set(agent.writes, output, author=agent.name)
                step.memory_updates[agent.writes] = output
            return output
        except Exception as exc:
            step.status = "error"
            step.error = str(exc)
            step.tools_used = tools_used
            if not isinstance(exc, AgentFlowError):
                raise AgentFlowError(f"El agente '{agent.name}' falló: {exc}") from exc
            raise
        finally:
            step.duration_ms = (time.perf_counter() - start) * 1000
            trace.steps.append(step)

    def _run_steps(
        self, steps: List[Step], user_input: str, previous: str, trace: RunTrace, counter: List[int]
    ) -> str:
        for raw in steps:
            if isinstance(raw, str) or (isinstance(raw, dict) and "agent" in raw):
                name = raw if isinstance(raw, str) else raw["agent"]
                if name not in self.agents:
                    raise AgentFlowError(f"El paso usa el agente '{name}', pero ese agente no está definido.")
                counter[0] += 1
                previous = self._run_agent(self.agents[name], user_input, previous, counter[0], trace)
            elif isinstance(raw, dict) and "branch" in raw:
                branch = raw["branch"] or {}
                condition = branch.get("when", {})
                start = time.perf_counter()
                taken = self.evaluate(condition, user_input, previous)
                counter[0] += 1
                desc = self.describe_condition(condition)
                trace.steps.append(
                    StepTrace(
                        index=counter[0],
                        kind="branch",
                        name="rama",
                        role="Decisión",
                        output=f"Si {desc} → {'sí, rama principal' if taken else 'no, rama alternativa'}",
                        duration_ms=(time.perf_counter() - start) * 1000,
                    )
                )
                chosen = branch.get("then", []) if taken else branch.get("else", [])
                previous = self._run_steps(list(chosen), user_input, previous, trace, counter)
            else:
                raise AgentFlowError(f"Paso no válido en el flujo: {raw!r}. Usa el nombre de un agente o una rama.")
        return previous

    def run(self, user_input: str = "", reset_memory: bool = True) -> RunTrace:
        """Ejecuta el flujo y devuelve una traza RunTrace.

        Si un agente falla definitivamente, lanza AgentFlowError; la traza parcial
        queda disponible en error.trace.
        """
        if not self.agents:
            raise AgentFlowError("El flujo no tiene agentes. Añade al menos uno con add_agent().")
        if reset_memory:
            self.memory.clear()
        user_input = "" if user_input is None else str(user_input)
        self.memory.set("input", user_input, author="usuario")
        trace = RunTrace(flow=self.name, input=user_input, provider=getattr(self.provider, "name", "custom"))
        start = time.perf_counter()
        try:
            output = self._run_steps(self.steps, user_input, user_input, trace, [0])
            trace.output = output
        except AgentFlowError as exc:
            trace.success = False
            trace.memory = self.memory.to_dict()
            trace.duration_ms = (time.perf_counter() - start) * 1000
            try:
                exc.trace = trace  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                pass
            raise
        trace.memory = self.memory.to_dict()
        trace.duration_ms = (time.perf_counter() - start) * 1000
        return trace

    def to_dict(self) -> Dict[str, Any]:
        """Exporta el flujo a un diccionario compatible con el formato JSON."""
        agents = []
        for agent in self.agents.values():
            item: Dict[str, Any] = {"name": agent.name, "role": agent.role}
            if agent.instructions:
                item["instructions"] = agent.instructions
            if agent.tools:
                item["tools"] = [t if isinstance(t, str) else t.name for t in agent.tools]
            if agent.reads:
                item["reads"] = list(agent.reads)
            if agent.writes:
                item["writes"] = agent.writes
            agents.append(item)
        return {"name": self.name, "description": self.description, "agents": agents, "steps": list(self.steps)}
