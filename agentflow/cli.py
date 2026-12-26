"""Interfaz de línea de comandos de AgentFlow."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import __version__
from .core import AgentFlowError, MockProvider, OpenAICompatibleProvider
from .loader import FlowValidationError, load_flow, validate_flow_dict

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")

DEMOS = [
    ("investigador_escritor.json", "beneficios de la inteligencia artificial open source"),
    ("soporte_triaje.json", "Es urgente: la aplicación no funciona y me cobraron dos veces"),
    ("soporte_triaje.json", "¿Cómo cambio mi foto de perfil?"),
]


def _provider(name: str, model: Optional[str], base_url: Optional[str]):
    if name == "openai":
        kwargs = {}
        if model:
            kwargs["model"] = model
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAICompatibleProvider(**kwargs)
    return MockProvider()


def _find_example(filename: str) -> Optional[str]:
    candidates = [
        os.path.join(EXAMPLES_DIR, filename),
        os.path.join(os.getcwd(), "examples", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def cmd_demo(args: argparse.Namespace) -> int:
    print("AgentFlow · demo local (sin clave de API, modo mock determinista)\n")
    ran = 0
    for filename, default_input in DEMOS:
        path = _find_example(filename)
        if not path:
            print(f"No se encontró el ejemplo '{filename}'. Ejecuta la demo desde la carpeta del proyecto.")
            continue
        flow = load_flow(path)
        print("=" * 72)
        trace = flow.run(default_input)
        print(trace.summary())
        print()
        ran += 1
    if not ran:
        return 1
    print("Listo. Prueba tu propio flujo con: python3 -m agentflow run examples/investigador_escritor.json --input \"tu tema\"")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    provider = _provider(args.provider, args.model, args.base_url)
    flow = load_flow(args.flow, provider=provider)
    user_input = args.input
    if user_input is None:
        if sys.stdin.isatty():
            user_input = input("Escribe la tarea para el flujo: ")
        else:
            user_input = sys.stdin.read().strip()
    trace = flow.run(user_input)
    if args.json:
        print(trace.to_json())
    else:
        print(trace.summary())
    if args.save:
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(trace.to_json())
        if not args.json:
            print(f"\nTraza guardada en {args.save}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if not os.path.exists(args.flow):
        print(f"No se encontró el archivo '{args.flow}'. Revisa la ruta.")
        return 1
    try:
        with open(args.flow, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        print(f"El archivo '{args.flow}' no es JSON válido: {exc.msg} (línea {exc.lineno}, columna {exc.colno}).")
        return 1
    errors = validate_flow_dict(data)
    if errors:
        print(f"El flujo '{args.flow}' tiene {len(errors)} problema(s):")
        for err in errors:
            print(f"  - {err}")
        return 1
    agents = ", ".join(a.get("name", a.get("id", "?")) for a in data["agents"])
    print(f"El flujo '{args.flow}' es válido. Agentes: {agents}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentflow",
        description="AgentFlow: orquesta agentes de IA en flujos sencillos, sin dependencias externas.",
    )
    parser.add_argument("--version", action="version", version=f"AgentFlow {__version__}")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Ejecuta los flujos de ejemplo en modo local gratuito.")
    demo.set_defaults(func=cmd_demo)

    run = sub.add_parser("run", help="Ejecuta un flujo definido en un archivo JSON.")
    run.add_argument("flow", help="Ruta al archivo JSON del flujo.")
    run.add_argument("--input", "-i", help="Texto de entrada para el flujo.")
    run.add_argument("--provider", choices=["mock", "openai"], default="mock",
                     help="mock = modo local gratis (por defecto); openai = API compatible con OpenAI.")
    run.add_argument("--model", help="Modelo a usar con --provider openai.")
    run.add_argument("--base-url", help="URL base de la API compatible con OpenAI.")
    run.add_argument("--json", action="store_true", help="Muestra la traza completa en JSON.")
    run.add_argument("--save", help="Guarda la traza JSON en un archivo.")
    run.set_defaults(func=cmd_run)

    validate = sub.add_parser("validate", help="Revisa un flujo JSON y explica los errores en español.")
    validate.add_argument("flow", help="Ruta al archivo JSON del flujo.")
    validate.set_defaults(func=cmd_validate)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except FlowValidationError as exc:
        print(str(exc))
        return 1
    except AgentFlowError as exc:
        print(f"Error: {exc}")
        trace = getattr(exc, "trace", None)
        if trace is not None:
            print()
            print(trace.summary())
        return 1
    except KeyboardInterrupt:
        print("\nCancelado.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
