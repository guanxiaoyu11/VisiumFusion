import os
import requests, concurrent.futures


def fetch(item):
    name, url = item
    r = requests.get(url, timeout=90)
    print(name, r.status_code, len(r.content), flush=True)
    if r.ok:
        open(name, "wb").write(r.content)


with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(
        pool.map(
            fetch,
            [
                (
                    "mgi.gaf.gz",
                    "https://current.geneontology.org/annotations/mgi.gaf.gz",
                ),
                ("go.obo", "https://current.geneontology.org/ontology/go-basic.obo"),
            ],
        )
    )
