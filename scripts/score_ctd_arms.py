"""Score several aspirin top-10 lists against CTD therapeutic associations, with one matching rule for every arm.

Match = MeSH id (name -> PubTator disease autocomplete top hit) in CTD's MeSH set, OR the repo's fuzzy-name rule
(src.evaluation.accuracy.match_ctd, token_sort_ratio >= 80 after MeSH de-inversion). Same rule for all arms.

usage: python score_arms.py <scratch> [run_json ...]
"""
import asyncio
import json
import sys

from src.data.disease_resolver import DiseaseResolver
from src.data.pubtator import PubTatorClient
from src.evaluation.accuracy import _deep_normalize_disease, match_ctd
from src.evaluation.ctd import CTDClient

SCRATCH = sys.argv[1]
OLD = ["stroke disorder", "acquired polycythemia vera", "myocardial infarction", "preeclampsia", "colorectal carcinoma",
       "venous thromboembolism", "Miscarriage", "coronary artery disorder", "transient ischemic attack", "Alzheimer disease"]
OLDER = ["Congenital palmoplantar and perioral keratoderma of Olmsted", "OLMSTED SYNDROME 1",
         "PALMOPLANTAR KERATODERMA, NONEPIDERMOLYTIC, FOCAL 2", "Venous Thromboembolism", "Venous Thrombosis",
         "Thromboembolism", "Pulmonary Embolism", "Pulmonary Embolism", "Deep vein thrombosis", "Adenocarcinoma of lung"]
WEB = ["Myocardial infarction", "Stroke", "Transient ischemic attack", "Pain", "Fever", "Rheumatoid arthritis",
       "Systemic lupus erythematosus", "Pericarditis", "Kawasaki disease", "Rheumatic fever"]
PLAIN_LLM = ["Rheumatoid arthritis", "Osteoarthritis", "Kawasaki disease", "Acute myocardial infarction", "Ischemic stroke",
             "Transient ischemic attack", "Coronary artery disease", "Ankylosing spondylitis", "Pericarditis", "Acute rheumatic fever"]


async def mesh_of(pt, name):
    hit = await pt.resolve_entity(name, "disease")
    return f"MESH:{hit['db_id']}" if hit and hit.get("db") == "ncbi_mesh" else None


RES = DiseaseResolver()


async def main():
    ctd = CTDClient()
    await ctd.load()
    gt_names = ctd.get_therapeutic_diseases("aspirin")
    gt_mesh = ctd.get_therapeutic_mesh_ids("aspirin")
    gt_deep = {_deep_normalize_disease(n) for n in gt_names}
    pt_rel = json.load(open(f"{SCRATCH}/aspirin_pubtator_treat.json"))
    pt_rel.sort(key=lambda x: -x["publications"])
    pubtator_top = [x["target"].removeprefix("@DISEASE_").replace("_", " ") for x in pt_rel[:10]]

    arms = {"Rev2 agent (Nov 6, output.txt)": OLDER, "Rev3 listwise (Nov 16, output_listwise_aspirin.txt)": OLD,
            "Web search (FDA/MedlinePlus/Cleveland Clinic)": WEB, "Plain LLM, no retrieval (owner's list)": PLAIN_LLM,
            "Raw PubTator treat count, no LLM": pubtator_top}
    for path in sys.argv[2:]:
        d = json.load(open(path, encoding="utf-8"))
        arms[f"Rev4: {path.rsplit('/', 1)[-1]}"] = [(a["disease_name"], a.get("aliases") or []) for a in d["prediction"]["associations"]]

    print(f"CTD therapeutic associations for aspirin: {len(gt_names)}\n")
    summary = []
    async with PubTatorClient() as pt:
        for title, rows in arms.items():
            hits, lines = [], []
            for i, row in enumerate(rows, 1):
                name, aliases = (row, []) if isinstance(row, str) else row
                mesh = await mesh_of(pt, name)
                r = (await RES.resolve_many([(None, name)])).get((None, name))
                meshes = ({mesh} if mesh else set()) | set(r.mesh_ids if r else [])
                ok, tier = match_ctd(name, None, gt_mesh, gt_deep, meshes or None)
                mesh = ",".join(sorted(meshes))
                hits.append(ok)
                lines.append(f"  {i:>2}. {name[:44]:<44} {'HIT ' + tier if ok else '-':<9} {mesh or ''}")
            p1, p5, p10 = int(hits[0]), sum(hits[:5]) / 5, sum(hits[:10]) / 10
            mrr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
            summary.append((title, p1, p5, p10, sum(hits[:10]) / len(gt_names), mrr))
            print(title)
            print("\n".join(lines))
            print(f"  P@1={p1}  P@5={p5:.1f}  P@10={p10:.1f}  hits@10={sum(hits[:10])}  R@10={sum(hits[:10]) / len(gt_names):.3f}\n")
    print("| Arm | P@1 | P@5 | P@10 | R@10 | MRR |\n|---|---|---|---|---|---|")
    for t, p1, p5, p10, r10, mrr in summary:
        print(f"| {t} | {p1:.0f} | {p5:.1f} | {p10:.1f} | {r10:.3f} | {mrr:.2f} |")


asyncio.run(main())
