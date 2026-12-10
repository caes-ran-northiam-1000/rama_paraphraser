import argparse, json
from .config import RamaConfig
from .pipeline import RamaParaphraserSystem
def main():
    parser=argparse.ArgumentParser(prog="rama",description="Rama Paraphraser V2"); sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("paraphrase"); p.add_argument("text"); p.add_argument("--threshold",type=float); p.add_argument("--max-retries",type=int); p.add_argument("--json",action="store_true"); sub.add_parser("info"); args=parser.parse_args(); cfg=RamaConfig.from_env()
    if args.command=="info": print(json.dumps({"version":"2.0.0","generator":cfg.generator_model,"embedding_model":cfg.embedding_model,"ranker_model":cfg.ranker_model,"score_threshold":cfg.score_threshold,"feedback_file":"data/feedback.tsv"},indent=2)); return
    if args.threshold is not None: cfg.score_threshold=args.threshold
    if args.max_retries is not None: cfg.max_retries=args.max_retries
    result=RamaParaphraserSystem(cfg).process(args.text); print(json.dumps(result.to_dict(),indent=2) if args.json else result.output)
if __name__=="__main__": main()
