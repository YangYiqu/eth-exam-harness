import base64,copy,io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from code_harness.question_input import solver_question,question_images,solver_history,load_question,retrieval_query
from code_harness.data import readable_content,user_content,packets,save
from code_harness.graph_feedback import StructuredModel,FeedbackWorkflow
from code_harness.graph_adaptive import validate_grounded

BAD='UNTRUSTED_PDF_TEXT_SHOULD_NOT_REACH_SOLVER'
SEED='RETRIEVAL_ONLY_QUERY_SHOULD_NOT_REACH_SOLVER'
IMAGE='data:image/png;base64,'+base64.b64encode(b'image fixture').decode()
Q={'id':'5.c.9','text':BAD,'initial_query':SEED,'retrieval_text':BAD,'image_data':[IMAGE]}

class ProjectionTests(unittest.TestCase):
    def test_group_locator_accepts_bounded_instructions_without_truncating(self):
        label='Locate all subquestions and preserve the requested option positions. '*3
        value=solver_question(dict(Q,target={'section':'Problem','label':label}))
        self.assertEqual(value['target']['label'],label)
        with self.assertRaises(ValueError):solver_question(dict(Q,target={'label':'x'*513}))
        with self.assertRaises(ValueError):solver_question(dict(Q,target={'section':'x'*121,'label':'a'}))
    def test_visual_default_drops_extracted_text_and_query(self):
        value=solver_question(Q)
        self.assertNotIn(BAD,json.dumps(value));self.assertNotIn(SEED,json.dumps(value))
        self.assertEqual(value['target'],{'section':'5.c','label':'9'})
        self.assertNotIn('text',value);self.assertEqual(value['input_mode'],'images')
    def test_explicit_target_preserves_caller_locator_without_inferring_formulas(self):
        value=solver_question(dict(Q,target={'section':'Methods','label':'iv'}))
        self.assertEqual(value['target'],{'section':'Methods','label':'iv'})
        with self.assertRaises(ValueError):solver_question(dict(Q,target={'label':'9','answer':'private'}))
    def test_text_mode_keeps_original_text_without_retrieval_query(self):
        q=dict(Q,input_mode='text');value=solver_question(q)
        self.assertEqual(value['text'],BAD);self.assertNotIn(SEED,json.dumps(value));self.assertEqual(question_images(q),[])
    def test_verified_text_requires_explicit_opt_in_and_separate_field(self):
        with self.assertRaises(ValueError):solver_question(dict(Q,input_mode='images_verified_text'))
        value=solver_question(dict(Q,input_mode='images_verified_text',verified_text='checked notation'))
        self.assertEqual(value['verified_text'],'checked notation');self.assertNotIn(BAD,json.dumps(value))
    def test_load_image_only_input_and_reject_private_extra_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'p.png').write_bytes(b'fixture')
            save(folder/'q.json',{'id':'p','images':['p.png'],'target':{'label':'p'}})
            self.assertEqual(solver_question(load_question(folder/'q.json'))['input_mode'],'images')
            save(folder/'q.json',{'id':'p','images':['p.png'],'rubric':'private'})
            with self.assertRaises(ValueError):load_question(folder/'q.json')
    def test_retrieval_seed_hidden_but_generated_query_kept_in_history(self):
        original=[{'tool':'web_search','query':SEED,'arguments':{'query':SEED},'status':'completed'},
            {'tool':'web_search','query':'model generated gap','arguments':{'query':'model generated gap'}}]
        result=solver_history(Q,original)
        self.assertNotIn(SEED,json.dumps(result));self.assertIn('model generated gap',json.dumps(result))
        self.assertEqual(original[0]['query'],SEED);self.assertEqual(retrieval_query(Q),SEED)
    def test_visual_program_transcription_does_not_match_against_broken_ocr(self):
        result=validate_grounded({'kind':'program','status':'verified','data':{'source':'print(3)'}},Q)
        self.assertEqual(result['source_provenance'],'model_image_transcription_unverified')
        with self.assertRaises(ValueError):validate_grounded({'kind':'program','status':'verified','data':{'source':'print(3)'}},dict(Q,input_mode='text'))
    def test_packet_direct_and_agent_visual_paths_both_exclude_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'p.png';p.write_bytes(b'image')
            packet={'exam_id':'exam','shared_context':BAD,'tasks':[{'id':'5.c.9','context':BAD,'question':BAD,
                'images':[{'path':str(p),'mime':'image/png','sha256':'fixture'}]}]}
            for fn in [readable_content,user_content]:
                value=fn(packet,'images');encoded=json.dumps(value)
                self.assertNotIn(BAD,encoded);self.assertIn('image_url',encoded);self.assertIn('5.c',encoded)
                self.assertIn(BAD,json.dumps(fn(packet,'text')))
    def test_packet_verified_mode_never_promotes_legacy_context(self):
        packet={'exam_id':'exam','shared_context':BAD,'verified_shared_context':'checked shared options','tasks':[
            {'id':'p','context':BAD,'question':BAD,'verified_text':'checked original code','images':[{'path':'unused','mime':'image/png','sha256':'fixture'}]}]}
        from code_harness.data import task_solver_question
        value=task_solver_question(packet['tasks'][0],packet,'images_verified_text')
        self.assertNotIn(BAD,json.dumps(value));self.assertIn('checked shared options',value['verified_text'])
    def test_transport_defense_strips_legacy_raw_question_before_wire_request(self):
        class Opener:
            def open(self,request,timeout=None):
                self.payload=json.loads(request.data)
                event={'choices':[{'delta':{'content':'Public answer.'},'finish_reason':'stop'}]}
                return io.BytesIO(('data: '+json.dumps(event)+'\n\n').encode())
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'TEST_Q_KEY':'fixture'}):
            model=StructuredModel({'base_url':'https://example.org/v1','model':'fixture','api_key_env':'TEST_Q_KEY','max_tokens':100},tmp)
            opener=Opener();model.provider.opener=opener
            model.answer('answer','Answer the target',{'question':Q},[IMAGE])
            payload=json.dumps(opener.payload)
            self.assertNotIn(BAD,payload);self.assertNotIn(SEED,payload);self.assertIn('image_url',payload)

class GraphFlowTests(unittest.TestCase):
    def test_ocr_absent_from_initial_decision_ground_code_audits_and_revision(self):
        calls=[]
        class Model:
            config={'code_response_mode':'fenced_source'}
            def answer(self,label,prompt,data,images=()):calls.append((label,copy.deepcopy(data),images));return 'A public candidate'
            def call(self,label,prompt,data,schema,validator=None,images=(),**kwargs):
                calls.append((label,copy.deepcopy(data),images))
                claim={'id':'C1','assertion':'Compute original operands','status':'established' if data.get('tool_evidence') else 'open','basis':'original_argument','argument':'Original operands can be summed','evidence_ids':[],'countercheck':'Check operand transcription against the image'}
                if label=='claim_ledger_initial':value={'questions':['Check the operands against the original image']}
                elif label.startswith('evidence_filter'):value={'assessments':[{'passage_id':p['passage_id'],'decision':'drop','reason':'General background not needed'} for p in data.get('passages',[])]}
                elif label.startswith('stopping_review'):value={'verdict':'ready','issue':'','reason':'The exact calculation is available','useful_action':'none'}
                elif label.startswith('gap_decide'):
                    action='finish' if data['tool_evidence'] else 'execute_code'
                    value={'action':action,'query':'Calculate the given operands' if action=='execute_code' else '',
                        'url_id':'','gap':'Need calculation' if action=='execute_code' else '',
                        'expected_observation':'Computed sum' if action=='execute_code' else '',
                        'reason':'Check original operands'}
                elif label.startswith('decide'):
                    action='finish' if data['tool_evidence'] else 'execute_code'
                    value={'target_id':'5.c.9','action':action,'query':'Calculate the given operands' if action=='execute_code' else '',
                        'url_id':'','working_conclusion':'Working candidate','missing_information':'Need calculation' if action=='execute_code' else '',
                        'expected_information':'Computed result' if action=='execute_code' else '', 'reason':'Check inputs' if action=='execute_code' else 'Calculation received',
                        'evidence_ids':[],'evidence_effect':'none'}
                elif label.startswith('ground_inputs'):value={'kind':'calculation','status':'verified','data':{'operands':[3,7]},'check_note':'Read from original image'}
                elif label.startswith('code_source'):value={'language':'python','code':'import json,sys\nd=json.load(sys.stdin)\nprint(json.dumps({"sum":sum(d["operands"])}))'}
                elif label.startswith('audit'):value={'assessment':'useful','finding':'Matches original image inputs','limitation':'','next_action':'keep'}
                elif label=='source_reading':return {'answer':'Read only the original target and actual source statements.'}
                else:raise AssertionError(label)
                if validator:validator(value)
                return value
        class Web:
            config={}
            def execute(self,name,args):
                self.last_raw_response={'results':[{'url':'https://example.org/reference','title':'Reference','raw_content':'General method reference with enough ordinary text to be retained. '*12}]}
                return {'status':'completed','query':args.get('query')}
        class Executor:
            def execute(self,call):return {'status':'completed','exit_code':0,'stdout':'{"sum":10}','stderr':'','truncated':False}
        with tempfile.TemporaryDirectory() as tmp:
            # Deliberately no text key: pure-image graph must not require an OCR surrogate.
            q={k:v for k,v in Q.items() if k!='text'}
            result=FeedbackWorkflow(Model(),Web(),Executor(),tmp).build().invoke({'question':q})
            self.assertIsNotNone(result['final']);self.assertEqual(result['code_count'],1)
            for label,data,images in calls:
                self.assertNotIn(BAD,json.dumps(data),label)
                if label.startswith('evidence_filter_light'):
                    # Retrieval triage gets only a retrieval cue, not solver input.
                    self.assertEqual(data['retrieval_focus'],SEED);self.assertFalse(images)
                    self.assertNotIn('question',data);self.assertNotIn('candidate',data)
                else:
                    self.assertNotIn(SEED,json.dumps(data),label);self.assertEqual(list(images),[IMAGE],label)
            self.assertTrue(any(label.startswith('audit_after') for label,_,_ in calls))
