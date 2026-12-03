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
            'evidence_sources': [{'source_id': 's1', 'excerpt': 'Idea A. Idea B. Idea C.'}]}
        self.checker = Mock()
        self.checker.check.side_effect = lambda text, packet: {
            'supported_sentences': int(bool(text)), 'unsupported_sentences': int(text == 'Evidence only.'),
            'sentence_labels': {},
        }
        self.judge = Mock()
        self.judge.model = "qwen3:8b"
        self.excerpt_items = [
            {'description': idea, 'covered': index < 2, 'reason': 'Matched' if index < 2 else 'Absent',
             'source_ids': ['s1']} for index, idea in enumerate(['A', 'B', 'C'])
        ]
        self.judge.request_json.return_value = {'excerpt_items': self.excerpt_items, 'items': [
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
        self.assertEqual(result['completeness']['missing_idea'], [{'id': 'k3', 'description': 'C', 'reason': 'Absent'}])
        self.assertEqual(result['minicheck']['fields']['evidence']['faithfulness'], .5)
        self.assertIsNone(result['minicheck']['fields']['contributions']['faithfulness'])
        self.assertAlmostEqual(result['minicheck']['average_score'], 3 / 4)
        prompt = self.judge.request_json.call_args.args[0]
        candidate = json.loads(prompt[prompt.index('{"checklist":'):])['candidate']
        self.assertEqual(set(candidate), {'summary', 'key_ideas', 'contributions'})
        self.assertEqual(self.checker.check.call_count, 4)

    def test_invalid_local_response_falls_back(self):
        fallback = Mock()
        fallback.model = "gemini-3.5-flash-lite"
        fallback.request_json.return_value = self.judge.request_json.return_value
        self.judge.request_json.return_value = {'excerpt_items': self.excerpt_items, 'items': []}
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
        self.judge.request_json.return_value = {'excerpt_items': self.excerpt_items, 'items': [
            {'idea_index': index, 'covered': index != 0, 'reason': 'Assessment'}
            for index in reversed(range(len(checklist['ideas'])))
        ]}
        result = self.evaluator_class(
            judge=self.judge, fact_checker=self.checker, checklist=path,
        ).evaluate(self.payload)['completeness']
        self.assertEqual(result['expected'], 13)
        self.assertEqual(result['score'], 12 / 13)
        self.assertEqual(result['missing_idea'], [{'id': 'k1', 'description': checklist['ideas'][0]['description'], 'reason': 'Assessment'}])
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

    def test_separate_checklist_and_excerpt_denominators(self):
        checklist = {'ideas': [{'id': f'k{i}', 'description': f'Idea {i}'} for i in range(5)]}
        self.judge.request_json.return_value['items'] = [
            {'idea_index': i, 'covered': i < 2, 'reason': 'Matched' if i < 2 else 'Missing details'}
            for i in range(5)
        ]
        result = self.evaluator_class(judge=self.judge, fact_checker=self.checker,
                                     checklist=checklist).evaluate(self.payload)
        self.assertEqual(result['completeness']['score'], .4)
        self.assertEqual(result['completeness']['expected'], 5)
        self.assertEqual(result['completeness_excerpt']['score'], 2 / 3)
        self.assertEqual(result['completeness_excerpt']['expected'], 3)
        self.assertEqual(result['completeness']['missing_idea'][0]['reason'], 'Missing details')
        self.assertEqual(result['completeness_excerpt']['missing_idea'][0]['reason'], 'Absent')

    def test_empty_sentences_and_excerpt_inventory_have_null_scores(self):
        self.checker.check.side_effect = lambda *args: {
            'supported_sentences': 0, 'unsupported_sentences': 0}
        self.judge.request_json.return_value['excerpt_items'] = []
        result = self.evaluator().evaluate(self.payload)
        self.assertIsNone(result['minicheck']['average_score'])
        self.assertIsNone(result['completeness_excerpt']['score'])
        self.assertEqual(result['completeness_excerpt']['expected'], 0)

    def test_unknown_excerpt_source_triggers_fallback(self):
        fallback = Mock(model='fallback:1')
        fallback.request_json.return_value = copy.deepcopy(self.judge.request_json.return_value)
        self.judge.request_json.return_value['excerpt_items'][0]['source_ids'] = ['unknown']
        result = self.evaluator(fallback_judge=fallback).evaluate(self.payload)
        self.assertEqual(result['evaluated_by'], 'fallback:1')
        fallback.request_json.assert_called_once()

    def test_default_uses_deepseek_and_reports_actual_model(self):
        from unittest.mock import patch
        local = Mock(model='deepseek-v4-pro')
        local.request_json.return_value = self.judge.request_json.return_value
        with patch('llm.evaluator.DeepSeekJudge', return_value=local) as factory:
            evaluator = self.evaluator_class(
                checklist={'ideas': [{'id': 'k1', 'description': 'A'},
                                     {'id': 'k2', 'description': 'B'},
                                     {'id': 'k3', 'description': 'C'}]}, fact_checker=self.checker)
            result = evaluator.evaluate(self.payload)
        factory.assert_called_once_with(model='deepseek-v4-pro')
        self.assertEqual(result['evaluated_by'], 'deepseek-v4-pro')

    def test_local_failure_does_not_silently_use_gemini(self):
        from unittest.mock import patch
        self.judge.request_json.side_effect = RuntimeError('Local unavailable')
        with patch('llm.evaluator.GeminiJudge') as gemini:
            with self.assertRaisesRegex(EvaluationError, 'automatic Gemini fallback is disabled'):
                self.evaluator().evaluate(self.payload)
        gemini.assert_not_called()

    def test_general_idea_coverage_instructions_apply_to_both_references(self):
        self.evaluator().evaluate(self.payload)
        prompt = self.judge.request_json.call_args.args[0]
        self.assertIn('BOTH checklist items and excerpt items', prompt)
        self.assertIn('central concept is present', prompt)
        self.assertIn('VQA-v2 and VQA-CP-v2', prompt)
        self.assertIn('never solely because supporting specifics are missing', prompt)

    def test_incomplete_checklist_response_fails_without_retry(self):
        complete = self.judge.request_json.return_value
        self.judge.request_json.side_effect = [
            {'items': complete['items'][:1], 'excerpt_items': self.excerpt_items}, complete]
        with self.assertRaisesRegex(EvaluationError, 'expected 3 items, received 1'):
            self.evaluator().evaluate(self.payload)
        self.judge.request_json.assert_called_once()
        self.assertEqual(self.checker.check.call_count, 4)
        schema = self.judge.request_json.call_args.args[1]
        self.assertEqual(schema['properties']['items']['minItems'], 3)
        self.assertEqual(schema['properties']['items']['maxItems'], 3)
        self.assertEqual(schema['properties']['items']['items']['properties']['idea_index']['maximum'], 2)

    def test_incomplete_response_reports_counts(self):
        self.judge.request_json.return_value = {'items': [], 'excerpt_items': self.excerpt_items}
        with self.assertRaisesRegex(EvaluationError, 'expected 3 items, received 0'):
            self.evaluator().evaluate(self.payload)
        self.judge.request_json.assert_called_once()


class DeepSeekJudgeTests(unittest.TestCase):
    def test_request_uses_deepseek_json_mode_and_schema(self):
        from llm.evaluator import DeepSeekJudge
        from unittest.mock import patch, MagicMock
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            'choices': [{'finish_reason': 'stop', 'message': {'content': '{"items": []}'}}]
        }).encode()
        with patch('llm.evaluator.urllib.request.urlopen', return_value=response) as send:
            result = DeepSeekJudge(api_key='test-key').request_json('Assess', {'type': 'object'})
        self.assertEqual(result, {'items': []})
        request = send.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, 'https://api.deepseek.com/chat/completions')
        self.assertEqual(body['model'], 'deepseek-v4-pro')
        self.assertEqual(body['response_format'], {'type': 'json_object'})
        self.assertIn('"type": "object"', body['messages'][0]['content'])
        send.assert_called_once()

    def test_missing_key_fails_before_request(self):
        from llm.evaluator import DeepSeekJudge
        from unittest.mock import patch
        with patch('llm.evaluator.urllib.request.urlopen') as send:
            with self.assertRaisesRegex(EvaluationError, 'DEEPSEEK_API_KEY'):
                DeepSeekJudge(api_key='').request_json('Assess', {})
        send.assert_not_called()

    def test_truncated_and_invalid_responses_fail_without_retry(self):
        from llm.evaluator import DeepSeekJudge
        from unittest.mock import patch, MagicMock
        for reason, content in [('length', '{}'), ('stop', ''), ('stop', 'invalid'), ('stop', '[]')]:
            with self.subTest(reason=reason, content=content):
                response = MagicMock()
                response.__enter__.return_value.read.return_value = json.dumps({
                    'choices': [{'finish_reason': reason, 'message': {'content': content}}]
                }).encode()
                with patch('llm.evaluator.urllib.request.urlopen', return_value=response) as send:
                    with self.assertRaises(EvaluationError):
                        DeepSeekJudge(api_key='test-key').request_json('Assess', {})
                send.assert_called_once()
