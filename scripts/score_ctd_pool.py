"""Wider-than-top-10 metrics on the internal rankings (pool, short list, final judged order), old vs new, + MMR lambda replay.

usage: python score_pool.py <scratch> <old_rev3_json> <new_json>
"""
import asyncio
import json
import sys

from src.agents.funnel_agent import mmr_order
from src.data.disease_resolver import DiseaseResolver
from src.data.pubtator import PubTatorClient
from src.evaluation.accuracy import _deep_normalize_disease, match_ctd
from src.evaluation.ctd import CTDClient
from src.graph.neo4j_connect import make_driver
from src.config.settings import Settings

SCRATCH, OLD, NEW = sys.argv[1:4]
RES = DiseaseResolver()


async def main():
    ctd = CTDClient(); await ctd.load()
    gt_mesh = ctd.get_therapeutic_mesh_ids("aspirin")
    gt_deep = {_deep_normalize_disease(n) for n in ctd.get_therapeutic_diseases("aspirin")}
    cache: dict[str, bool] = {}

    async def hit(pt, name):
        if name not in cache:
            h = await pt.resolve_entity(name, "disease")
            r = (await RES.resolve_many([(None, name)])).get((None, name))
            meshes = ({f"MESH:{h['db_id']}"} if h and h.get("db") == "ncbi_mesh" else set()) | set(r.mesh_ids if r else [])
            cache[name] = match_ctd(name, None, gt_mesh, gt_deep, meshes or None)[0]
        return cache[name]

    def ap(flags, k):
        got, s = 0, 0.0
        for i, f in enumerate(flags[:k], 1):
            if f:
                got += 1; s += got / i
        return s / max(1, got)

    old, new = json.load(open(OLD, encoding="utf-8")), json.load(open(NEW, encoding="utf-8"))
    rows = []
    async with PubTatorClient() as pt:
        async def report(title, names):
            flags = [await hit(pt, n) for n in names]
            rows.append((title, len(names), sum(flags[:10]), sum(flags[:20]), sum(flags[:30]), sum(flags), ap(flags, 30)))

        await report("Rev3 pool order (69)", [c["label"] for c in old["funnel"]["pool"]])
        await report("Rev3 short list order (30)", [c["label"] for c in old["funnel"]["short_list"]])
        await report("Rev4 pool order (evidence score)", [c["label"] for c in new["funnel"]["pool"]])
        await report("Rev4 short list order (evidence score)", [c["label"] for c in new["funnel"]["short_list"]])
        await report("Rev4 judge listwise rank only", list(new["audit"]["judge_ranks"]))
        await report("Rev4 final order (RRF + MMR 0.7)", list(new["audit"]["model_ranks"]))

        # MMR lambda replay: rebuild the fused order, then re-apply MMR with stored embeddings.
        short = [c["representative_id"] for c in new["funnel"]["short_list"]]
        label_of = {c["representative_id"]: c["label"] for c in new["funnel"]["short_list"]}
        id_of = {v: k for k, v in label_of.items()}
        jr = {id_of[l]: r for l, r in new["audit"]["judge_ranks"].items()}
        k = new["audit"].get("rank_fusion_k", 10)
        sr = {d: i for i, d in enumerate(short, 1)}
        fused = {d: 1 / (k + r) + 1 / (k + sr[d]) for d, r in jr.items()}
        franks = {d: i for i, d in enumerate(sorted(fused, key=lambda d: (-fused[d], sr[d])), 1)}
        s = Settings()
        drv = make_driver(s.neo4j_uri, s.neo4j_username, s.neo4j_password)
        with drv.session(database=s.neo4j_database) as ses:
            vecs = {r["id"]: r["e"] for r in ses.run("MATCH (d:Disease) WHERE d.id IN $ids RETURN d.id AS id, d.embedding AS e", ids=short).data() if r["e"]}
        drv.close()
        excluded = {e["disease"] for e in new["excluded"]}
        for lam in (1.0, 0.85, 0.7, 0.5):
            order = mmr_order(franks, vecs, lam)
            names = [label_of[d] for d in sorted(order, key=order.get) if label_of[d] not in excluded]
            await report(f"  replay: RRF + MMR lambda={lam} (judge-excluded removed)", names)

    print("| Ranking | n | hits@10 | hits@20 | hits@30 | hits(all) | AP@30 |\n|---|---|---|---|---|---|---|")
    for t, n, h10, h20, h30, hall, a in rows:
        print(f"| {t} | {n} | {h10} | {h20} | {h30} | {hall} | {a:.2f} |")


asyncio.run(main())
