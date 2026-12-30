import argparse
from rag import init, ingest, ask
p=argparse.ArgumentParser()
p.add_argument("action",choices=["init","ingest","ask"])
p.add_argument("value",nargs="?")
a=p.parse_args()
if a.action=="init":
    init(); print("Initialized")
elif a.action=="ingest":
    if not a.value: p.error("Provide a file path")
    print(ingest(a.value))
else:
    if not a.value: p.error("Provide a question")
    result=ask(a.value)
    print(result["answer"])
    print("Sources:", [(x["name"],x["chunk"]) for x in result["sources"]])
