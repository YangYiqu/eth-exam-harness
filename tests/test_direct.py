import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from code_harness.direct import run_direct, export_direct
from code_harness.direct import validate_direct_config
from code_harness.agent import solve
from code_harness.data import load, save, readable_content
from test_harness import CONFIG, PACKET, Scripted


class DirectTests(unittest.TestCase):
    def test_direct_config_rejects_agent_or_tools(self):
        with self.assertRaises(ValueError):
            validate_direct_config({'provider': CONFIG['provider'], 'agent': {'max_tool_calls': 0}})

    def test_readable_input_does_not_expose_image_hash_references(self):
        packet = copy.deepcopy(PACKET)
        packet['tasks'][0]['images'] = [{'sha256': 'SECRET_HASH_LABEL', 'path': 'unused', 'mime': 'image/png'}]
        text = readable_content(packet, 'text')
        self.assertIn('QUESTION ID: 1.a', text)
        self.assertNotIn('SECRET_HASH_LABEL', text)
        self.assertNotIn('image_ids', text)

    def test_raw_baseline_never_enters_agent_or_repairs_format(self):
        provider = Scripted(['1.a: 5. This is plain text, not JSON.'])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / 'q.json', {'exam_id': 'demo', 'tasks': [{'id': '1.a', 'question': '2+3?'}]})
            with patch('code_harness.agent.solve', side_effect=AssertionError('No agent in direct baseline')):
                run_direct({'provider': CONFIG['provider']}, root / 'q.json', root / 'run', provider)
            self.assertEqual(len(provider.seen), 1)
            prompt = provider.seen[0][0]['content']
            for term in ['action', 'tool', 'JSON', 'repair']:
                self.assertNotIn(term, prompt)
            raw = load(root / 'run/raw_answers.json')
            self.assertEqual(raw['batches'][0]['raw_answer'], '1.a: 5. This is plain text, not JSON.')
            save(root / 'map.json', {'exam_id': 'demo', 'batches': [{'group': '1.a', 'part_ids': ['1']}]})
            export_direct(root / 'run/raw_answers.json', root / 'map.json', root / 'scoring.json')
            self.assertEqual(load(root / 'scoring.json')['answers']['1'], raw['batches'][0]['raw_answer'])

    def test_direct_does_not_reinterpret_tool_intent_as_an_answer(self):
        text = '{"action":"tool","tool_name":"ocr"}'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root / 'q.json', {'tasks': [{'id': 'q', 'question': 'test'}]})
            run_direct({'provider': CONFIG['provider']}, root / 'q.json', root / 'run', Scripted([text]))
            self.assertEqual(load(root / 'run/raw_answers.json')['batches'][0]['raw_answer'], text)
            self.assertEqual(load(root / 'run/manifest.json')['format_repairs'], 0)

    def test_selection_array_is_serialized_without_changing_answer(self):
        obj = {'action': 'final', 'answers': {'1.a': ['B', 'D']}}
        provider = Scripted([json.dumps(obj)])
        result = solve(PACKET, provider, None, CONFIG, lambda e: None)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['model_final_answers'], obj['answers'])
        self.assertEqual(json.loads(result['answers']['1.a']), ['B', 'D'])
        self.assertEqual(len(provider.seen), 1)

    def test_unknown_tool_feedback_names_real_actions(self):
        provider = Scripted(['{"action":"tool","tool_name":"image_viewer"}',
                             '{"action":"final","answers":{"1.a":5}}'])
        config = copy.deepcopy(CONFIG)
        config['agent']['max_tool_calls'] = 0
        result = solve(PACKET, provider, None, config, lambda e: None)
        self.assertEqual(result['answers']['1.a'], '5')
        self.assertIn('enabled actions: []', provider.seen[1][-1]['content'])
        self.assertIn('are NOT available', provider.seen[1][-1]['content'])
        self.assertNotIn('A tool request must occupy', provider.seen[0][0]['content'])


if __name__ == '__main__':
    unittest.main()
