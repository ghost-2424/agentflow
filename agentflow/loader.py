"""Carga y valida flujos de AgentFlow desde archivos JSON, con errores claros en español."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from .core import (
    BUILTIN_TOOLS,
    Agent,
    AgentFlowError,
    Flow,
    MockProvider,
    OpenAICompatibleProvider,
    Tool,
)

__all__ = ["FlowValidationError", "flow_from_dict", "load_flow", "validate_flow_dict"]

CONDITION_KEYS = {"memory", "input_contains", "output_contains", "all", "any", "not"}
AGENT_KEYS = {
    "name", "id", "role", "instructions", "tools", "writes", "reads",
    "retries", "backoff", "mock_response", "tool_mode", "model",
}


class FlowValidationError(AgentFlowError):
    """El archivo JSON del flujo tiene un problema. El mensaje explica cómo arreglarlo."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = list(errors)
        super().__init__("El flujo no es válido:\n" + "\n".join(f"  - {e}" for e in self.errors))


def _check_condition(cond: Any, path: str, errors: List[str]) -> None:
    if not isinstance(cond, dict) or not cond:
        errors.append(f"{path}: la condición 'when' debe ser un objeto, por ejemplo {{\"input_contains\": \"urgente\"}}.")
        return
    if not (set(cond) & CONDITION_KEYS):
        errors.append(
            f"{path}: condición no reconocida. Usa 'memory', 'input_contains', 'output_contains', 'all', 'any' o 'not'."
        )
    for group in ("all", "any"):
        if group in cond:
            if not isinstance(cond[group], list):
                errors.append(f"{path}.{group}: debe ser una lista de condiciones.")
            else:
                for i, sub in enumerate(cond[group]):
                    _check_condition(sub, f"{path}.{group}[{i}]", errors)
    if "not" in cond:
        _check_condition(cond["not"], f"{path}.not", errors)


def _check_steps(steps: Any, path: str, names: set, errors: List[str]) -> None:
    if not isinstance(steps, list):
        errors.append(f"{path}: debe ser una lista de pasos.")
        return
    for i, step in enumerate(steps):
        where = f"{path}[{i}]"
        if isinstance(step, str):
            if step not in names:
                errors.append(f"{where}: el agente '{step}' no está definido en 'agents'.")
        elif isinstance(step, dict) and "agent" in step:
            if step["agent"] not in names:
                errors.append(f"{where}: el agente '{step['agent']}' no está definido en 'agents'.")
        elif isinstance(step, dict) and "branch" in step:
            branch = step["branch"]
            if not isinstance(branch, dict):
                errors.append(f"{where}.branch: debe ser un objeto con 'when' y 'then'.")
                continue
            if "when" not in branch:
                errors.append(f"{where}.branch: falta la condición 'when'.")
            else:
                _check_condition(branch["when"], f"{where}.branch.when", errors)
            if "then" not in branch:
                errors.append(f"{where}.branch: falta la lista 'then' (qué hacer si se cumple la condición).")
            else:
                _check_steps(branch["then"], f"{where}.branch.then", names, errors)
            if "else" in branch:
                _check_steps(branch["else"], f"{where}.branch.else", names, errors)
        else:
            errors.append(f"{where}: paso no válido. Usa el nombre de un agente o un objeto con 'branch'.")


def validate_flow_dict(data: Any) -> List[str]:
    """Devuelve una lista de errores (vacía si el flujo es válido)."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["El contenido principal debe ser un objeto JSON que empiece con { y termine con }."]

    if "name" in data and not isinstance(data["name"], str):
        errors.append("'name' debe ser un texto, por ejemplo \"mi_flujo\".")

    agents = data.get("agents")
    names: set = set()
    if not isinstance(agents, list) or not agents:
        errors.append("Falta la lista 'agents' con al menos un agente.")
        agents = []
    for i, agent in enumerate(agents):
        where = f"agents[{i}]"
        if not isinstance(agent, dict):
            errors.append(f"{where}: cada agente debe ser un objeto con 'name'.")
            continue
        name = agent.get("name", agent.get("id"))
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{where}: falta el nombre del agente ('name').")
        elif name in names:
            errors.append(f"{where}: el nombre '{name}' está repetido; cada agente necesita un nombre único.")
        else:
            names.add(name)
        for key in ("role", "instructions", "writes", "mock_response", "model"):
            if key in agent and not isinstance(agent[key], str):
                errors.append(f"{where}.{key}: debe ser un texto.")
        if "tools" in agent and not (
            isinstance(agent["tools"], list) and all(isinstance(t, str) for t in agent["tools"])
        ) and not isinstance(agent["tools"], str):
            errors.append(f"{where}.tools: debe ser una lista de nombres de herramientas.")
        if "reads" in agent and not (
            isinstance(agent["reads"], list) and all(isinstance(t, str) for t in agent["reads"])
        ) and not isinstance(agent["reads"], str):
            errors.append(f"{where}.reads: debe ser una lista de claves de memoria.")
        if "retries" in agent and (
            not isinstance(agent["retries"], int) or isinstance(agent["retries"], bool) or agent["retries"] < 0
        ):
            errors.append(f"{where}.retries: debe ser un número entero 0 o mayor.")
        if "backoff" in agent and (
            not isinstance(agent["backoff"], (int, float)) or isinstance(agent["backoff"], bool) or agent["backoff"] < 0
        ):
            errors.append(f"{where}.backoff: debe ser un número 0 o mayor (segundos).")
        if "tool_mode" in agent and agent["tool_mode"] not in ("auto", "always", "never"):
            errors.append(f"{where}.tool_mode: usa 'auto', 'always' o 'never'.")
        unknown = set(agent) - AGENT_KEYS
        if unknown:
            errors.append(f"{where}: campos desconocidos: {', '.join(sorted(unknown))}.")

    tool_names = set(BUILTIN_TOOLS)
    tools = data.get("tools", [])
    if not isinstance(tools, list):
        errors.append("'tools' debe ser una lista.")
        tools = []
    for i, tool in enumerate(tools):
        where = f"tools[{i}]"
        if isinstance(tool, str):
            if tool not in BUILTIN_TOOLS:
                errors.append(
                    f"{where}: la herramienta '{tool}' no existe. Disponibles: {', '.join(sorted(BUILTIN_TOOLS))}."
                )
            tool_names.add(tool)
        elif isinstance(tool, dict):
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                errors.append(f"{where}: falta el nombre de la herramienta ('name').")
                continue
            kind = tool.get("type", "builtin")
            if kind == "builtin" and name not in BUILTIN_TOOLS and "template" not in tool:
                errors.append(
                    f"{where}: la herramienta '{name}' no es integrada. Usa una de: {', '.join(sorted(BUILTIN_TOOLS))}, "
                    "o define 'template' para crear una herramienta de texto."
                )
            if "template" in tool and not isinstance(tool["template"], str):
                errors.append(f"{where}.template: debe ser un texto.")
            tool_names.add(name)
        else:
            errors.append(f"{where}: cada herramienta debe ser un texto o un objeto con 'name'.")

    for i, agent in enumerate(agents):
        if isinstance(agent, dict):
            refs = agent.get("tools", [])
            if isinstance(refs, str):
                refs = [refs]
            if isinstance(refs, list):
                for ref in refs:
                    if isinstance(ref, str) and ref not in tool_names:
                        errors.append(
                            f"agents[{i}].tools: la herramienta '{ref}' no está declarada ni es integrada."
                        )

    if "steps" in data:
        _check_steps(data["steps"], "steps", names, errors)

    provider = data.get("provider", "mock")
    if provider not in ("mock", "openai"):
        errors.append(f"'provider' debe ser 'mock' (local y gratis) u 'openai' (compatible con OpenAI). Recibido: {provider!r}.")
    return errors


def _template_tool(name: str, template: str, description: str, keywords: List[str]) -> Tool:
    def handler(argument: str, memory: Optional[Any] = None) -> str:
        text = template.replace("{input}", str(argument))
        if memory is not None:
            for key, value in memory.to_dict().items():
                text = text.replace("{memory." + key + "}", str(value))
        return text

    return Tool(name, handler, description, keywords)


def flow_from_dict(data: Dict[str, Any], provider: Optional[Any] = None) -> Flow:
    """Crea un Flow a partir de un diccionario ya validado (o lo valida antes)."""
    errors = validate_flow_dict(data)
    if errors:
        raise FlowValidationError(errors)

    if provider is None:
        if data.get("provider", "mock") == "openai":
            cfg = data.get("provider_config", {}) or {}
            provider = OpenAICompatibleProvider(
                base_url=cfg.get("base_url", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
                model=cfg.get("model", "gpt-4o-mini"),
            )
        else:
            provider = MockProvider()

    flow = Flow(name=data.get("name", "flujo"), provider=provider, description=data.get("description", ""))

    for tool in data.get("tools", []) or []:
        if isinstance(tool, str):
            flow.add_tool(BUILTIN_TOOLS[tool]())
        elif "template" in tool:
            flow.add_tool(
                _template_tool(tool["name"], tool["template"], tool.get("description", ""), tool.get("keywords", []))
            )
        else:
            base = BUILTIN_TOOLS[tool["name"]]()
            if "keywords" in tool:
                base.keywords = [str(k).lower() for k in tool["keywords"]]
            if "description" in tool:
                base.description = tool["description"]
            flow.add_tool(base)

    for item in data["agents"]:
        kwargs: Dict[str, Any] = {
            "name": item.get("name", item.get("id")),
            "role": item.get("role", ""),
            "instructions": item.get("instructions", ""),
            "tools": item.get("tools", []),
            "writes": item.get("writes"),
            "reads": item.get("reads", []),
            "mock_response": item.get("mock_response"),
            "tool_mode": item.get("tool_mode", "auto"),
            "model": item.get("model"),
        }
        if "retries" in item:
            kwargs["retries"] = item["retries"]
        if "backoff" in item:
            kwargs["backoff"] = item["backoff"]
        flow.add_agent(Agent(**kwargs), append_step=False)

    if "steps" in data:
        flow.set_steps(data["steps"])
    else:
        flow.set_steps(list(flow.agents.keys()))
    return flow


def load_flow(path: str, provider: Optional[Any] = None) -> Flow:
    """Lee un archivo JSON y devuelve un Flow listo para ejecutar."""
    if not os.path.exists(path):
        raise FlowValidationError([f"No se encontró el archivo '{path}'. Revisa la ruta."])
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise FlowValidationError(
            [f"El archivo '{path}' no es JSON válido: {exc.msg} (línea {exc.lineno}, columna {exc.colno}). "
             "Revisa comas, comillas y llaves."]
        ) from exc
    except OSError as exc:
        raise FlowValidationError([f"No se pudo leer '{path}': {exc}"]) from exc
    return flow_from_dict(data, provider=provider)
