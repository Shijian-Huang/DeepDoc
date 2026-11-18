import copy
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from llm.evaluator import EvaluationError, build_evaluation_prompt, evaluate_pipeline_output


class PipelineEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads((Path(__file__).parent / 'data/benchmark_runs/v1/ollama-qwen3-8b/acl-2020.acl-main.642/run-1.json').read_text())
        self.judge = Mock()

        def assess(candidate, packet):
            dimension = {'covered': int(bool(candidate)), 'partial_covered': 0,
                         'expected': 1, 'missing': [] if candidate else ['Missing central content']}
            return {'key_ideas': copy.deepcopy(dimension), 'contributions': copy.deepcopy(dimension),
                    'hallucinated_claims': [], 'total_summary_claims': int(bool(candidate))}
        self.judge.evaluate.side_effect = assess

    def test_reference_input_evaluates_each_field_against_excerpts(self):
        result = evaluate_pipeline_output(self.payload, judge=self.judge)['fields']
        self.assertEqual(set(result), {'key_ideas', 'contributions', 'evidence', 'summary'})
        self.assertEqual(result['contributions']['completeness'], 0)
        self.assertIsNone(result['contributions']['faithfulness'])
        self.assertEqual(result['summary']['faithfulness'], 1)
        calls = self.judge.evaluate.call_args_list
        self.assertEqual(len(calls), 4)
        for call in calls:
            candidate, packet = call.args
            self.assertEqual(json.loads(packet.text)[0]['excerpt'], self.payload['result']['evidence_sources'][0]['excerpt'])
            self.assertIn('document_summary.' + packet.evaluation_field, build_evaluation_prompt(candidate, packet))
        self.assertEqual(calls[2].args[0].splitlines()[0], self.payload['result']['document_summary']['evidence'][0]['claim'])
        self.assertEqual(calls[3].args[0], self.payload['result']['document_summary']['summary'])

    def test_supported_wrappers(self):
        for payload in (self.payload['result'], {'results': self.payload['result']}):
            self.assertEqual(len(evaluate_pipeline_output(payload, judge=self.judge)['fields']), 4)

    def test_invalid_input_fails_before_judge(self):
        self.payload['result']['evidence_sources'][0]['excerpt'] = ''
        with self.assertRaises(EvaluationError):
            evaluate_pipeline_output(self.payload, judge=self.judge)
        self.judge.evaluate.assert_not_called()

    def test_unsupported_claim_reduces_faithfulness(self):
        original = self.judge.evaluate.side_effect
        def assess(candidate, packet):
            result = original(candidate, packet)
            if candidate:
                result['hallucinated_claims'] = [{'claim': 'Unsupported', 'reason': 'Absent', 'evidence': None}]
            return result
        self.judge.evaluate.side_effect = assess
        result = evaluate_pipeline_output(self.payload, judge=self.judge)
        self.assertEqual(result['fields']['summary']['faithfulness'], 0)


class PipelineEvaluatorTests(unittest.TestCase):
    def setUp(self):
        from llm.evaluator import PipelineEvaluator
        self.evaluator_class = PipelineEvaluator
        self.payload = {'document_summary': {
            'key_ideas': ['Idea A.'], 'contributions': [],
            'evidence': [{'claim': 'Evidence only.'}], 'summary': 'Idea B.'},
            'evidence_sources': [{'excerpt': 'Idea A. Idea B. Idea C.'}]}
        self.checker = Mock()
        self.checker.check.side_effect = lambda text, packet: {
            'supported_sentences': int(bool(text)), 'unsupported_sentences': int(text == 'Evidence only.'),
            'sentence_labels': {},
        }
        self.judge = Mock()
        self.judge.model = "qwen3:8b"
        self.judge.request_json.return_value = {'items': [
            {'idea_index': 0, 'covered': True, 'reason': 'Idea A.'},
            {'idea_index': 1, 'covered': True, 'reason': 'Idea B.'},
            {'idea_index': 2, 'covered': False, 'reason': 'Absent'},
        ]}

    def evaluator(self, **kwargs):
        return self.evaluator_class(judge=self.judge, fact_checker=self.checker,
                                    checklist={'ideas': [{'id': f'k{index}', 'description': idea}
                                                        for index, idea in enumerate(['A', 'B', 'C'], 1)]}, **kwargs)

    def test_scores_union_and_saves_minicheck(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested/minicheck.json'
            result = self.evaluator(minicheck_output_path=path).evaluate(self.payload)
            self.assertEqual(json.loads(path.read_text()), result['minicheck'])
        self.assertEqual(result['evaluated_by'], 'qwen3:8b')
        self.assertEqual(result['completeness']['score'], 2 / 3)
        self.assertEqual(result['completeness']['missing_idea'], [{'id': 'k3', 'description': 'C'}])
        self.assertEqual(result['minicheck']['fields']['evidence']['faithfulness'], .5)
        self.assertIsNone(result['minicheck']['fields']['contributions']['faithfulness'])
        self.assertAlmostEqual(result['minicheck']['average_score'], 2.5 / 3)
        prompt = self.judge.request_json.call_args.args[0]
        candidate = json.loads(prompt[prompt.index('{"checklist":'):])['candidate']
        self.assertEqual(set(candidate), {'summary', 'key_ideas', 'contributions'})
        self.assertEqual(self.checker.check.call_count, 4)

    def test_invalid_local_response_falls_back(self):
        fallback = Mock()
        fallback.model = "gemini-3.5-flash-lite"
        fallback.request_json.return_value = self.judge.request_json.return_value
        self.judge.request_json.return_value = {'items': []}
        result = self.evaluator(fallback_judge=fallback).evaluate(self.payload)
        self.assertEqual(result['completeness']['covered'], 2)
        self.assertEqual(result['evaluated_by'], 'gemini-3.5-flash-lite')
        fallback.request_json.assert_called_once()

    def test_checklist_is_required(self):
        with self.assertRaises(TypeError):
            self.evaluator_class(judge=self.judge, fact_checker=self.checker)
        self.judge.request_json.assert_not_called()

    def test_null_checklist_fails_before_models(self):
        evaluator = self.evaluator_class(
            judge=self.judge, fact_checker=self.checker, checklist=None)
        with self.assertRaises(EvaluationError):
            evaluator.evaluate(self.payload)
        self.checker.check.assert_not_called()
        self.judge.request_json.assert_not_called()

    def test_cli_requires_checklist(self):
        from scripts.evaluate_pipeline import parse_args
        from contextlib import redirect_stderr
        from io import StringIO
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            parse_args(['--input', 'run.json', '--output', 'evaluation.json'])
        self.assertEqual(error.exception.code, 2)

    def test_invalid_input_never_calls_models(self):
        self.payload['evidence_sources'] = []
        with self.assertRaises(EvaluationError):
            self.evaluator().evaluate(self.payload)
        self.checker.check.assert_not_called()
        self.judge.request_json.assert_not_called()

    def test_structured_checklist_file_preserves_metadata_and_ids(self):
        path = Path(__file__).parent / 'data/checklists/acl-2020.acl-main.642.json'
        checklist = json.loads(path.read_text())
        self.judge.request_json.return_value = {'items': [
            {'idea_index': index, 'covered': index != 0, 'reason': 'Assessment'}
            for index in reversed(range(len(checklist['ideas'])))
        ]}
        result = self.evaluator_class(
            judge=self.judge, fact_checker=self.checker, checklist=path,
        ).evaluate(self.payload)['completeness']
        self.assertEqual(result['expected'], 13)
        self.assertEqual(result['score'], 12 / 13)
        self.assertEqual(result['missing_idea'], [{'id': 'k1', 'description': checklist['ideas'][0]['description']}])
        self.assertEqual(result['checklist'], checklist)
        self.assertEqual(result['items'][0]['idea_id'], 'k1')
        prompt = self.judge.request_json.call_args.args[0]
        sent = json.loads(prompt[prompt.index('{"checklist":'):])
        self.assertEqual(sent['checklist'], checklist['ideas'])

    def test_invalid_structured_checklists_fail_before_models(self):
        for ideas in (['A', 'B'], [{'id': 'k1', 'description': 'A'}, 'B'],
                      [{'id': 'k1'}], [{'description': 'A'}],
                      [{'id': 'k1', 'description': ' '}],
                      [{'id': 'k1', 'description': 'A'}, {'id': 'k1', 'description': 'B'}]):
            with self.subTest(ideas=ideas), self.assertRaises(EvaluationError):
                self.evaluator_class(judge=self.judge, fact_checker=self.checker,
                                     checklist={'ideas': ideas}).evaluate(self.payload)
        self.checker.check.assert_not_called()
        self.judge.request_json.assert_not_called()
