# AgentFlow

<p>
  <img alt="Licencia MIT" src="https://img.shields.io/badge/licencia-MIT-2563EB">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-0071E3">
  <img alt="Sin dependencias" src="https://img.shields.io/badge/dependencias-0-1D1D1F">
  <img alt="CI" src="https://github.com/ghost-2424/agentflow/actions/workflows/ci.yml/badge.svg">
</p>

**AgentFlow** es un orquestador open source y sencillo de flujos multi-agente de IA, escrito en **Python puro**. Conecta varios agentes (por ejemplo *Investigador → Escritor → Revisor*), deja que compartan una memoria, usen herramientas y te muestra paso a paso qué hizo cada uno.

Incluye un **modo local gratuito** (mock determinista), así que puedes practicar flujos completos **sin clave de API y sin pagar nada**.

- Web oficial y simulador en vivo: **https://ghost-2424.github.io/agentflow/**
- Repositorio: **https://github.com/ghost-2424/agentflow**

## Ventajas

- **Sin dependencias externas**: solo la biblioteca estándar de Python. No necesitas `pip install` nada.
- **Modo local gratis para practicar**: el proveedor `mock` genera respuestas deterministas en español según el rol de cada agente.
- **Memoria compartida**: cada agente puede guardar su resultado con `writes` y leer el de otros con `reads`.
- **Flujos en secuencia o con ramas**: decide qué agente sigue según la entrada, la memoria o la respuesta anterior.
- **Herramientas**: usa herramientas integradas (`contar_palabras`, `resumir`, `mayusculas`, `buscar_memoria`) o crea las tuyas con una función de Python.
- **Reintentos automáticos**: si el proveedor falla, AgentFlow reintenta con espera creciente (backoff).
- **Trazas claras**: cada paso registra rol, tiempo, intentos, herramientas usadas y cambios en la memoria.
- **Compatible con cualquier modelo**: adaptador HTTP para APIs compatibles con OpenAI usando `urllib`.
- **Flujos en JSON**: define tus agentes en un archivo fácil de leer, con errores explicados en español.

## Instalación rápida

```bash
git clone https://github.com/ghost-2424/agentflow.git
cd agentflow
python3 -m agentflow demo
```

No hace falta instalar nada más. Solo necesitas Python 3.9 o superior.

## Uso desde la terminal

```bash
# Ejecuta los ejemplos incluidos en modo local gratuito
python3 -m agentflow demo

# Ejecuta un flujo con tu propio texto
python3 -m agentflow run examples/investigador_escritor.json --input "energía solar"

# Mira la traza completa en JSON
python3 -m agentflow run examples/soporte_triaje.json --input "Es urgente, no funciona" --json

# Revisa si un flujo JSON está bien escrito
python3 -m agentflow validate examples/soporte_triaje.json
```

Para usar un modelo real compatible con OpenAI:

```bash
export OPENAI_API_KEY="tu-clave"
python3 -m agentflow run examples/investigador_escritor.json --input "energía solar" --provider openai --model gpt-4o-mini
```

## Uso desde Python

```python
from agentflow import Agent, Flow

flujo = Flow("articulo")
flujo.add_agent(Agent("investigador", role="Investigador", writes="hallazgos"))
flujo.add_agent(Agent("escritor", role="Escritor", reads=["hallazgos"], writes="borrador"))
flujo.add_agent(Agent("revisor", role="Revisor", reads=["borrador"]))

traza = flujo.run("beneficios de la IA open source")
print(traza.summary())
```

### Ramas

```python
flujo = Flow("soporte")
flujo.add_agent(Agent("clasificador", role="Clasificador", writes="clasificacion"))
flujo.add_agent(Agent("urgente", role="Soporte urgente"), append_step=False)
flujo.add_agent(Agent("general", role="Soporte general"), append_step=False)

flujo.branch({"memory": "clasificacion", "contains": "urgente"}, then=["urgente"], otherwise=["general"])
print(flujo.run("Es urgente, la app no funciona").summary())
```

## Formato JSON de un flujo

```json
{
  "name": "investigador_escritor",
  "provider": "mock",
  "agents": [
    { "name": "investigador", "role": "Investigador", "writes": "hallazgos" },
    { "name": "escritor", "role": "Escritor", "reads": ["hallazgos"], "writes": "borrador" },
    { "name": "revisor", "role": "Revisor", "reads": ["borrador"] }
  ],
  "steps": [
    "investigador",
    "escritor",
    {
      "branch": {
        "when": { "input_contains": "resumen" },
        "then": ["revisor"],
        "else": ["revisor"]
      }
    }
  ]
}
```

| Campo | Para qué sirve |
| --- | --- |
| `name` | Nombre del agente (único). |
| `role` | Rol del agente; el modo local lo usa para generar la respuesta. |
| `instructions` | Instrucciones para el agente. |
| `writes` | Clave de memoria donde guarda su respuesta. |
| `reads` | Claves de memoria que recibe como contexto. |
| `tools` | Herramientas que puede usar. |
| `retries` / `backoff` | Reintentos extra y espera base en segundos. |
| `mock_response` | Plantilla de respuesta en modo local. Admite `{input}`, `{memory.clave}` y `{tool.nombre}`. |

Condiciones de rama disponibles: `memory` (con `equals`, `not_equals`, `contains` o `exists`), `input_contains`, `output_contains`, `all`, `any` y `not`.

## Ejemplos incluidos

- `examples/investigador_escritor.json`: Investigador → Escritor → Revisor, con memoria compartida y herramienta.
- `examples/soporte_triaje.json`: clasifica un mensaje de soporte y elige entre atención urgente o general (rama).

## Pruebas

```bash
python3 -m unittest discover -s tests -v
```

## Estructura

```
agentflow/
  __init__.py     API pública: Agent, Flow, Tool, Memory, RunTrace
  core.py         Orquestador, memoria, herramientas, proveedores y trazas
  loader.py       Carga y validación de flujos JSON
  cli.py          Línea de comandos
  __main__.py     Permite python3 -m agentflow
examples/         Flujos de ejemplo
tests/            Pruebas con unittest
docs/index.html   Web oficial con simulador interactivo
```

## Contribuir

Lee [CONTRIBUTING.md](CONTRIBUTING.md). Toda ayuda es bienvenida.

## Licencia

MIT © 2026 AgentFlow Contributors. Consulta [LICENSE](LICENSE).
