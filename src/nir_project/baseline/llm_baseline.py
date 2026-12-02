import argparse,json,os,time
from urllib.request import Request, urlopen
from nir_project.extraction.normalization import load_dictionary
from pathlib import Path
from nir_project.extraction.schema import validate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default='data/annotations/dev.jsonl'); p.add_argument('--output',default='results/baseline/predictions.jsonl'); p.add_argument('--model'); p.add_argument('--prepare',action='store_true'); p.add_argument('--config',choices=['B0','B1','B2'],default='B0'); p.add_argument('--backend',choices=['ollama','openai'],default='ollama'); a=p.parse_args()
    prompt=Path('configs/prompts/extraction.txt').read_text(encoding='utf-8'); rows=[json.loads(l) for l in Path(a.input).read_text(encoding='utf-8').splitlines() if l.strip()]
    if a.config != 'B0':
        names=['general'] if a.config=='B1' else ['general','construction','masonry','triggers']
        prompt+='\nСправочные знания (не источник фактов): '+json.dumps({n:load_dictionary(n) for n in names},ensure_ascii=False)
    if not a.prepare and not a.model: p.error('--model required')
    if not a.prepare and a.backend=='openai':
        if not a.model or not os.getenv('OPENAI_API_KEY'): p.error('model and OPENAI_API_KEY required, or use --prepare')
        from openai import OpenAI
        client=OpenAI()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output,'w',encoding='utf-8') as out:
        for row in rows:
            inp={k:row[k] for k in ('fragment_id','doc_id','page','text','context') if k in row}; request=prompt+'\n'+json.dumps(inp,ensure_ascii=False)
            result={'fragment_id':row['fragment_id'],'prompt':request,'configuration':a.config}
            if not a.prepare:
                result['model']=a.model
                started=time.perf_counter()
                try:
                    if a.backend=='ollama':
                        payload=dict(model=a.model,prompt=request,stream=False,format='json',options=dict(temperature=0,seed=42,num_predict=4096,num_ctx=8192))
                        req=Request('http://localhost:11434/api/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
                        with urlopen(req,timeout=600) as response: payload_result=json.load(response)
                        result['raw']=payload_result['response']; result['input_tokens']=payload_result.get('prompt_eval_count'); result['output_tokens']=payload_result.get('eval_count')
                    else:
                        response=client.responses.create(model=a.model,input=request); result['raw']=response.output_text; result['input_tokens']=getattr(response.usage,'input_tokens',None); result['output_tokens']=getattr(response.usage,'output_tokens',None)
                    result['relations']=validate(json.loads(result['raw'])['relations'],row['text'])
                except Exception as e: result['error']=str(e)
                finally: result['elapsed_seconds']=time.perf_counter()-started
            out.write(json.dumps(result,ensure_ascii=False)+'\n'); out.flush()
if __name__=='__main__': main()
