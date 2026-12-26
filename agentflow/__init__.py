"""AgentFlow: orquestador multi-agente sencillo, sin dependencias externas.

Uso rápido:

    from agentflow import Agent, Flow

    flujo = Flow("demo")
    flujo.add_agent(Agent("investigador", role="Investigador", writes="notas"))
    flujo.add_agent(Agent("redactor", role="Redactor", reads=["notas"]))
    traza = flujo.run("¿Qué es la IA open source?")
    print(traza.output)
"""

from .core import (
    Agent,
    AgentFlowError,
    Flow,
    Memory,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    RunTrace,
    StepTrace,
    Tool,
)
from .loader import FlowValidationError, flow_from_dict, load_flow, validate_flow_dict

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentFlowError",
    "Flow",
    "FlowValidationError",
    "Memory",
    "MockProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "RunTrace",
    "StepTrace",
    "Tool",
    "flow_from_dict",
    "load_flow",
    "validate_flow_dict",
    "__version__",
]
