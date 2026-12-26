"""Pruebas de AgentFlow (unittest, sin dependencias externas)."""

import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agentflow  # noqa: E402
from agentflow import (  # noqa: E402
    Agent,
    AgentFlowError,
    Flow,
    Memory,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    RunTrace,
    Tool,
)
from agentflow.cli import main  # noqa: E402
from agentflow.loader import FlowValidationError, flow_from_dict, load_flow, validate_flow_dict  # noqa: E402

EXAMPLES = os.path.join(ROOT, "examples")


class FlakyProvider:
    """Proveedor de prueba que falla las primeras 'failures' veces."""

    name = "flaky"

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def complete(self, agent, prompt, context=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderError("fallo temporal simulado")
        return f"respuesta tras {self.calls} llamadas"


class MemoryTests(unittest.TestCase):
    def test_set_get_and_history(self):
        mem = Memory()
        mem.set("clave", "valor", author="agente")
        self.assertEqual(mem.get("clave"), "valor")
        self.assertTrue(mem.has("clave"))
        self.assertIn("clave", mem)
        self.assertEqual(mem.history[0]["author"], "agente")
        mem["otra"] = 3
        self.assertEqual(mem["otra"], 3)
        self.assertEqual(len(mem), 2)
        self.assertEqual(mem.to_dict(), {"clave": "valor", "otra": 3})

    def test_default_delete_clear(self):
        mem = Memory({"a": 1})
        self.assertEqual(mem.get("no_existe", "x"), "x")
        mem.delete("a")
        self.assertFalse(mem.has("a"))
        mem.set("b", 2)
        mem.clear()
        self.assertEqual(len(mem), 0)
        self.assertEqual(mem.history, [])

    def test_empty_key_rejected(self):
        with self.assertRaises(AgentFlowError):
            Memory().set("", 1)

    def test_to_dict_is_copy(self):
        mem = Memory({"a": 1})
        data = mem.to_dict()
        data["a"] = 99
        self.assertEqual(mem.get("a"), 1)


class ToolTests(unittest.TestCase):
    def test_tool_single_argument(self):
        tool = Tool("doble", lambda x: x + x)
        self.assertEqual(tool("ab"), "abab")

    def test_tool_with_memory(self):
        tool = Tool("leer", lambda x, memory: memory.get("k"))
        mem = Memory({"k": "v"})
        self.assertEqual(tool("x", mem), "v")

    def test_tool_error_is_clear(self):
        def boom(x):
            raise ValueError("roto")

        with self.assertRaises(AgentFlowError) as ctx:
            Tool("boom", boom)("x")
        self.assertIn("boom", str(ctx.exception))

    def test_invalid_tool(self):
        with self.assertRaises(AgentFlowError):
            Tool("", lambda x: x)
        with self.assertRaises(AgentFlowError):
            Tool("x", "no es función")

    def test_unknown_tool_in_flow(self):
        flow = Flow()
        flow.add_agent(Agent("a", tools=["no_existe"], tool_mode="always"))
        with self.assertRaises(AgentFlowError) as ctx:
            flow.run("hola")
        self.assertIn("no_existe", str(ctx.exception))


class AgentTests(unittest.TestCase):
    def test_defaults(self):
        agent = Agent("investigador")
        self.assertEqual(agent.role, "Investigador")
        self.assertEqual(agent.retries, 2)

    def test_invalid_agent(self):
        with self.assertRaises(AgentFlowError):
            Agent("")
        with self.assertRaises(AgentFlowError):
            Agent("a", retries=-1)
        with self.assertRaises(AgentFlowError):
            Agent("a", backoff=-1)
        with self.assertRaises(AgentFlowError):
            Agent("a", tool_mode="quizás")

    def test_duplicate_agent(self):
        flow = Flow()
        flow.add_agent(Agent("a"))
        with self.assertRaises(AgentFlowError):
            flow.add_agent(Agent("a"))

    def test_empty_flow(self):
        with self.assertRaises(AgentFlowError):
            Flow().run("x")


class SequentialFlowTests(unittest.TestCase):
    def build(self):
        flow = Flow("articulo")
        flow.add_agent(Agent("investigador", role="Investigador", writes="hallazgos"))
        flow.add_agent(Agent("escritor", role="Escritor", reads=["hallazgos"], writes="borrador"))
        flow.add_agent(Agent("revisor", role="Revisor", reads=["borrador"], writes="final"))
        return flow

    def test_runs_in_order(self):
        trace = self.build().run("energía solar")
        self.assertIsInstance(trace, RunTrace)
        self.assertEqual([s.name for s in trace.agent_steps], ["investigador", "escritor", "revisor"])
        self.assertTrue(trace.success)
        self.assertEqual(trace.output, trace.steps[-1].output)
        self.assertIn("energía solar", trace.output)

    def test_shared_memory(self):
        trace = self.build().run("energía solar")
        for key in ("input", "hallazgos", "borrador", "final"):
            self.assertIn(key, trace.memory)
        self.assertIn("Memoria[hallazgos]", trace.steps[1].input)
        self.assertEqual(trace.steps[0].memory_updates["hallazgos"], trace.memory["hallazgos"])

    def test_timings_recorded(self):
        trace = self.build().run("tema")
        for step in trace.steps:
            self.assertGreaterEqual(step.duration_ms, 0)
        self.assertGreaterEqual(trace.duration_ms, 0)

    def test_deterministic_mock(self):
        a = self.build().run("mismo tema")
        b = self.build().run("mismo tema")
        self.assertEqual(a.output, b.output)

    def test_trace_json_and_summary(self):
        trace = self.build().run("tema")
        data = json.loads(trace.to_json())
        self.assertEqual(data["flow"], "articulo")
        self.assertEqual(len(data["steps"]), 3)
        summary = trace.summary()
        self.assertIn("Resultado final", summary)
        self.assertIn("investigador", summary)

    def test_custom_steps_order(self):
        flow = self.build()
        flow.set_steps(["revisor", {"agent": "investigador"}])
        trace = flow.run("tema")
        self.assertEqual([s.name for s in trace.steps], ["revisor", "investigador"])

    def test_unknown_step_agent(self):
        flow = self.build()
        flow.set_steps(["fantasma"])
        with self.assertRaises(AgentFlowError):
            flow.run("tema")

    def test_mock_response_template(self):
        flow = Flow()
        flow.add_agent(Agent("a", writes="dato", mock_response="dato de {input}"))
        flow.add_agent(Agent("b", reads=["dato"], mock_response="recibí: {memory.dato} / {agent}"))
        trace = flow.run("hola")
        self.assertEqual(trace.output, "recibí: dato de hola / b")

    def test_to_dict_roundtrip(self):
        data = self.build().to_dict()
        flow = flow_from_dict(data)
        self.assertEqual(len(flow.run("x").agent_steps), 3)

    def test_memory_reset_between_runs(self):
        flow = self.build()
        flow.run("uno")
        trace = flow.run("dos")
        self.assertEqual(trace.memory["input"], "dos")
        self.assertNotIn("uno", trace.memory["hallazgos"])


class BranchingTests(unittest.TestCase):
    def build(self):
        flow = Flow("ramas")
        flow.add_agent(Agent("clasificador", role="Clasificador", writes="clasificacion"))
        flow.add_agent(Agent("urgente", mock_response="ruta urgente"), append_step=False)
        flow.add_agent(Agent("normal", mock_response="ruta normal"), append_step=False)
        flow.add_agent(Agent("cierre", mock_response="cierre: {memory.ruta}"), append_step=False)
        flow.steps = ["clasificador"]
        flow.branch({"memory": "clasificacion", "contains": "urgente"}, ["urgente"], ["normal"])
        flow.steps.append("cierre")
        return flow

    def test_branch_then(self):
        trace = self.build().run("es urgente")
        names = [s.name for s in trace.agent_steps]
        self.assertEqual(names, ["clasificador", "urgente", "cierre"])
        self.assertIn("sí", [s for s in trace.steps if s.kind == "branch"][0].output)

    def test_branch_else(self):
        trace = self.build().run("hola")
        self.assertEqual([s.name for s in trace.agent_steps], ["clasificador", "normal", "cierre"])

    def test_input_contains_and_logic(self):
        flow = Flow()
        flow.add_agent(Agent("inicio", mock_response="inicio"), append_step=False)
        flow.add_agent(Agent("si", mock_response="si"), append_step=False)
        flow.add_agent(Agent("no", mock_response="no"), append_step=False)
        flow.steps = ["inicio"]
        flow.branch({"all": [{"input_contains": "a"}, {"not": {"input_contains": "b"}}]}, ["si"], ["no"])
        self.assertEqual(flow.run("a").output, "si")
        self.assertEqual(flow.run("a b").output, "no")
        flow.steps = ["inicio", {"branch": {"when": {"any": [{"input_contains": "x"}, {"output_contains": "inicio"}]},
                                            "then": ["si"], "else": ["no"]}}]
        self.assertEqual(flow.run("nada").output, "si")

    def test_equals_exists_not_equals(self):
        flow = Flow()
        flow.memory.set("k", "v")
        self.assertTrue(flow.evaluate({"memory": "k", "equals": "V"}, "", ""))
        self.assertFalse(flow.evaluate({"memory": "k", "not_equals": "v"}, "", ""))
        self.assertTrue(flow.evaluate({"memory": "k", "exists": True}, "", ""))
        self.assertFalse(flow.evaluate({"memory": "zz", "exists": True}, "", ""))
        self.assertTrue(flow.evaluate({"memory": "zz", "not_equals": "v"}, "", ""))
        self.assertTrue(flow.evaluate({"memory": "k"}, "", ""))
        with self.assertRaises(AgentFlowError):
            flow.evaluate({"raro": 1}, "", "")
        with self.assertRaises(AgentFlowError):
            flow.evaluate("texto", "", "")

    def test_nested_branch(self):
        flow = Flow()
        for n in ("a", "b", "c"):
            flow.add_agent(Agent(n, mock_response=n), append_step=False)
        flow.steps = [{"branch": {"when": {"input_contains": "1"}, "then": [
            {"branch": {"when": {"input_contains": "2"}, "then": ["a"], "else": ["b"]}}], "else": ["c"]}}]
        self.assertEqual(flow.run("1 2").output, "a")
        self.assertEqual(flow.run("1").output, "b")
        self.assertEqual(flow.run("0").output, "c")

    def test_example_support_branches(self):
        path = os.path.join(EXAMPLES, "soporte_triaje.json")
        urgent = load_flow(path).run("Es urgente, no funciona")
        normal = load_flow(path).run("¿Cómo cambio mi foto?")
        self.assertIn("equipo_urgente", [s.name for s in urgent.agent_steps])
        self.assertIn("soporte_general", [s.name for s in normal.agent_steps])
        self.assertIn("respuesta_final", urgent.memory)


class ToolCallingTests(unittest.TestCase):
    def test_builtin_tool_always(self):
        flow = Flow()
        flow.add_agent(Agent("contador", tools=["contar_palabras"], tool_mode="always"))
        trace = flow.run("uno dos tres")
        self.assertEqual(trace.steps[0].tools_used[0]["result"], "3 palabras")
        self.assertIn("3 palabras", trace.output)

    def test_auto_mode_keywords(self):
        flow = Flow()
        flow.add_agent(Agent("r", tools=["resumir"], tool_mode="auto"))
        self.assertEqual(flow.run("hola mundo").steps[0].tools_used, [])
        self.assertEqual(len(flow.run("quiero un resumen").steps[0].tools_used), 1)

    def test_never_mode(self):
        flow = Flow()
        flow.add_agent(Agent("r", tools=["mayusculas"], tool_mode="never"))
        self.assertEqual(flow.run("hola").steps[0].tools_used, [])

    def test_custom_tool(self):
        flow = Flow()
        flow.add_tool(Tool("saludar", lambda x: f"hola {x}", keywords=[]))
        flow.add_agent(Agent("a", tools=["saludar"]))
        trace = flow.run("mundo")
        self.assertEqual(trace.steps[0].tools_used[0]["result"], "hola mundo")

    def test_buscar_memoria_tool(self):
        flow = Flow()
        flow.add_agent(Agent("inv", role="Investigador", writes="notas_energia", mock_response="la energia solar es renovable"))
        flow.add_agent(Agent("b", tools=["buscar_memoria"], tool_mode="always"))
        trace = flow.run("buscar energia")
        self.assertIn("notas_energia", trace.steps[1].tools_used[0]["result"])

    def test_template_tool_from_json(self):
        data = {
            "agents": [{"name": "a", "tools": ["eco"], "tool_mode": "always"}],
            "tools": [{"name": "eco", "template": "eco: {input}"}],
        }
        trace = flow_from_dict(data).run("hey")
        self.assertEqual(trace.steps[0].tools_used[0]["result"], "eco: hey")


class RetryTests(unittest.TestCase):
    def test_retry_succeeds(self):
        provider = FlakyProvider(failures=2)
        sleeps = []
        flow = Flow(provider=provider, sleep=sleeps.append)
        flow.add_agent(Agent("a", retries=2, backoff=0.5))
        trace = flow.run("x")
        self.assertEqual(trace.steps[0].attempts, 3)
        self.assertEqual(sleeps, [0.5, 1.0])
        self.assertIn("3 llamadas", trace.output)

    def test_retry_exhausted(self):
        provider = FlakyProvider(failures=10)
        flow = Flow(provider=provider, sleep=lambda s: None)
        flow.add_agent(Agent("a", retries=1, backoff=0))
        with self.assertRaises(AgentFlowError) as ctx:
            flow.run("x")
        self.assertIn("2 intento(s)", str(ctx.exception))
        trace = ctx.exception.trace
        self.assertFalse(trace.success)
        self.assertEqual(trace.steps[-1].status, "error")

    def test_no_retries(self):
        provider = FlakyProvider(failures=1)
        flow = Flow(provider=provider, sleep=lambda s: None)
        flow.add_agent(Agent("a", retries=0))
        with self.assertRaises(AgentFlowError):
            flow.run("x")
        self.assertEqual(provider.calls, 1)

    def test_none_response_retried(self):
        class NoneProvider:
            name = "none"

            def complete(self, agent, prompt, context=None):
                return None

        flow = Flow(provider=NoneProvider(), sleep=lambda s: None)
        flow.add_agent(Agent("a", retries=1))
        with self.assertRaises(AgentFlowError):
            flow.run("x")


class ProviderTests(unittest.TestCase):
    def test_mock_roles(self):
        provider = MockProvider()
        for role in ("Investigador", "Estratega", "Redactor", "Editor", "Clasificador", "Soporte", "Resumen", "Técnico", "Otro"):
            out = provider.complete(Agent("x", role=role), "p", {"input": "tema"})
            self.assertTrue(out)
        self.assertEqual(len(provider.calls), 9)

    def test_mock_latency(self):
        provider = MockProvider(latency=0.001)
        self.assertTrue(provider.complete(Agent("x"), "p"))

    def test_openai_requires_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            provider = OpenAICompatibleProvider(api_key=None)
            with self.assertRaises(ProviderError) as ctx:
                provider.complete(Agent("a"), "hola")
            self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_openai_success(self):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "  hola desde el modelo "}}]}).encode()

        def fake_urlopen(request, timeout=None):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode())
            captured["auth"] = request.get_header("Authorization")
            return FakeResponse()

        provider = OpenAICompatibleProvider(api_key="clave-de-prueba", base_url="https://ejemplo.test/v1/", model="m1")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            flow = Flow(provider=provider)
            flow.add_agent(Agent("a", role="Redactor", instructions="Sé breve."))
            trace = flow.run("hola")
        self.assertEqual(trace.output, "hola desde el modelo")
        self.assertEqual(captured["url"], "https://ejemplo.test/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer clave-de-prueba")
        self.assertEqual(captured["body"]["model"], "m1")
        self.assertEqual(trace.provider, "openai")

    def test_openai_http_error(self):
        def fake_urlopen(request, timeout=None):
            raise urllib.error.HTTPError(request.full_url, 500, "error", {}, None)

        provider = OpenAICompatibleProvider(api_key="k")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(ProviderError) as ctx:
                provider.complete(Agent("a"), "hola")
        self.assertIn("500", str(ctx.exception))

    def test_openai_url_error_and_bad_format(self):
        def fake_urlopen(request, timeout=None):
            raise urllib.error.URLError("sin red")

        provider = OpenAICompatibleProvider(api_key="k")
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(ProviderError):
                provider.complete(Agent("a"), "hola")

        class BadResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"{}"

        with mock.patch("urllib.request.urlopen", lambda r, timeout=None: BadResponse()):
            with self.assertRaises(ProviderError):
                provider.complete(Agent("a"), "hola")


class LoaderTests(unittest.TestCase):
    def test_load_examples(self):
        for name in ("investigador_escritor.json", "soporte_triaje.json"):
            flow = load_flow(os.path.join(EXAMPLES, name))
            trace = flow.run("tema de prueba")
            self.assertTrue(trace.success)
            self.assertGreaterEqual(len(trace.agent_steps), 3)

    def test_missing_file(self):
        with self.assertRaises(FlowValidationError) as ctx:
            load_flow("/no/existe/flujo.json")
        self.assertIn("No se encontró", str(ctx.exception))

    def test_invalid_json(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write("{ roto ")
            path = fh.name
        try:
            with self.assertRaises(FlowValidationError) as ctx:
                load_flow(path)
            self.assertIn("no es JSON válido", str(ctx.exception))
        finally:
            os.unlink(path)

    def test_validation_errors_in_spanish(self):
        errors = validate_flow_dict({"agents": [{"role": "x"}, {"name": "a"}, {"name": "a", "retries": -1, "tool_mode": "?"},
                                                {"name": "b", "tools": ["nada"], "raro": 1}],
                                     "steps": ["zzz", {"branch": {"then": []}}, 5, {"branch": {"when": {"raro": 1}, "then": "x", "else": 3}}],
                                     "provider": "otro", "tools": ["inexistente", 4, {"x": 1}]})
        text = "\n".join(errors)
        self.assertIn("falta el nombre", text)
        self.assertIn("repetido", text)
        self.assertIn("retries", text)
        self.assertIn("tool_mode", text)
        self.assertIn("no está definido", text)
        self.assertIn("'when'", text)
        self.assertIn("paso no válido", text)
        self.assertIn("provider", text)
        self.assertIn("campos desconocidos", text)
        self.assertGreater(len(errors), 8)

    def test_root_must_be_object(self):
        self.assertTrue(validate_flow_dict([1, 2]))
        self.assertTrue(validate_flow_dict({}))
        self.assertTrue(validate_flow_dict({"agents": "x", "tools": "x", "name": 3, "steps": "x"}))
        self.assertTrue(validate_flow_dict({"agents": ["x", {"name": "a", "role": 1, "tools": [1], "reads": [2], "backoff": -1}]}))

    def test_condition_validation(self):
        base = {"agents": [{"name": "a"}]}
        bad = dict(base, steps=[{"branch": {"when": {"all": "x", "not": 3, "any": [5]}, "then": []}}])
        self.assertGreaterEqual(len(validate_flow_dict(bad)), 3)
        bad2 = dict(base, steps=[{"branch": {"when": "x", "then": []}}])
        self.assertTrue(validate_flow_dict(bad2))
        bad3 = dict(base, steps=[{"branch": "x"}])
        self.assertTrue(validate_flow_dict(bad3))
        bad4 = dict(base, steps=[{"branch": {"when": {}, "then": []}}])
        self.assertTrue(validate_flow_dict(bad4))

    def test_openai_provider_from_json(self):
        flow = flow_from_dict({"provider": "openai", "agents": [{"name": "a"}]})
        self.assertIsInstance(flow.provider, OpenAICompatibleProvider)
        flow2 = flow_from_dict({"agents": [{"id": "a", "tools": "contar_palabras"}]}, provider=MockProvider())
        self.assertIn("a", flow2.agents)

    def test_tools_declared_variants(self):
        data = {"agents": [{"name": "a"}], "tools": [{"name": "resumir", "keywords": ["x"], "description": "d"}, "mayusculas"]}
        self.assertEqual(validate_flow_dict(data), [])
        flow = flow_from_dict(data)
        self.assertEqual(flow.tools["resumir"].keywords, ["x"])
        self.assertTrue(validate_flow_dict({"agents": [{"name": "a"}], "tools": [{"name": "desconocida"}]}))
        self.assertTrue(validate_flow_dict({"agents": [{"name": "a"}], "tools": [{"template": "x"}]}))
        self.assertTrue(validate_flow_dict({"agents": [{"name": "a"}], "tools": [{"name": "t", "template": 3}]}))


class CliTests(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_demo(self):
        code, out = self.run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIn("investigador_escritor", out)
        self.assertIn("soporte_triaje", out)

    def test_run_and_json(self):
        path = os.path.join(EXAMPLES, "investigador_escritor.json")
        code, out = self.run_cli(["run", path, "--input", "clima"])
        self.assertEqual(code, 0)
        self.assertIn("Resultado final", out)
        code, out = self.run_cli(["run", path, "--input", "clima", "--json"])
        self.assertEqual(json.loads(out)["input"], "clima")

    def test_run_save(self):
        path = os.path.join(EXAMPLES, "investigador_escritor.json")
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "traza.json")
            code, out = self.run_cli(["run", path, "-i", "clima", "--save", target])
            self.assertEqual(code, 0)
            with open(target, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["flow"], "investigador_escritor")

    def test_run_stdin(self):
        path = os.path.join(EXAMPLES, "investigador_escritor.json")
        with mock.patch("sys.stdin", io.StringIO("desde stdin")):
            sys.stdin.isatty = lambda: False
            code, out = self.run_cli(["run", path])
        self.assertEqual(code, 0)
        self.assertIn("desde stdin", out)

    def test_validate(self):
        code, out = self.run_cli(["validate", os.path.join(EXAMPLES, "soporte_triaje.json")])
        self.assertEqual(code, 0)
        self.assertIn("válido", out)
        code, out = self.run_cli(["validate", "/no/existe.json"])
        self.assertEqual(code, 1)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write('{"agents": []}')
            path = fh.name
        try:
            code, out = self.run_cli(["validate", path])
            self.assertEqual(code, 1)
            self.assertIn("problema", out)
        finally:
            os.unlink(path)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            fh.write("{no")
            path = fh.name
        try:
            code, out = self.run_cli(["validate", path])
            self.assertEqual(code, 1)
        finally:
            os.unlink(path)

    def test_run_errors(self):
        code, out = self.run_cli(["run", "/no/existe.json", "--input", "x"])
        self.assertEqual(code, 1)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump({"agents": [{"name": "a", "retries": 0}], "steps": ["b"]}, fh)
            path = fh.name
        try:
            code, out = self.run_cli(["run", path, "--input", "x"])
            self.assertEqual(code, 1)
        finally:
            os.unlink(path)

    def test_run_openai_without_key(self):
        path = os.path.join(EXAMPLES, "investigador_escritor.json")
        with mock.patch.dict(os.environ, {}, clear=True):
            code, out = self.run_cli(["run", path, "--input", "x", "--provider", "openai", "--model", "m",
                                      "--base-url", "http://127.0.0.1:9/v1"])
        self.assertEqual(code, 1)
        self.assertIn("clave de API", out)

    def test_help_and_version(self):
        code, out = self.run_cli([])
        self.assertEqual(code, 0)
        self.assertIn("demo", out)
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli(["--version"])
        self.assertEqual(ctx.exception.code, 0)

    def test_public_api(self):
        for name in ("Agent", "Flow", "Tool", "Memory", "RunTrace"):
            self.assertTrue(hasattr(agentflow, name))
        self.assertTrue(agentflow.__version__)


if __name__ == "__main__":
    unittest.main()
