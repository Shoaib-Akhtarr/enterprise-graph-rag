import json
import os
import random
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_PATH = os.path.join(ROOT, "data", "sec_10k_corpus.json")
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts")
BENCH_DIR = os.path.join(ROOT, "benchmarks")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(BENCH_DIR, exist_ok=True)


class TransE(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, dim: int = 32):
        super().__init__()
        self.ent_emb = nn.Embedding(num_entities, dim)
        self.rel_emb = nn.Embedding(num_relations, dim)
        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def score(self, h, r, t):
        # Lower L2 distance = higher plausibility
        return -torch.norm(self.ent_emb(h) + self.rel_emb(r) - self.ent_emb(t), p=2, dim=-1)


def main():
    torch.manual_seed(42)
    random.seed(42)

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    triples = data["triples"]
    entities = sorted(list({t["source"] for t in triples} | {t["target"] for t in triples}))
    relations = sorted(list({t["relation"] for t in triples}))
    ent2id = {e: i for i, e in enumerate(entities)}
    rel2id = {r: i for i, r in enumerate(relations)}

    pos_idx = [(ent2id[t["source"]], rel2id[t["relation"]], ent2id[t["target"]]) for t in triples]
    model = TransE(len(entities), len(relations), dim=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-4)
    loss_fn = nn.MarginRankingLoss(margin=1.0)

    loss_history = []
    pos_tensor = torch.tensor(pos_idx, dtype=torch.long)

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        # Corrupt tails for negative sampling
        neg_tails = torch.randint(0, len(entities), (len(pos_idx),))
        h, r, t = pos_tensor[:, 0], pos_tensor[:, 1], pos_tensor[:, 2]
        pos_scores = model.score(h, r, t)
        neg_scores = model.score(h, r, neg_tails)
        target = torch.ones_like(pos_scores)
        loss = loss_fn(pos_scores, neg_scores, target)
        loss.backward()
        optimizer.step()
        if epoch % 40 == 0 or epoch == 1:
            loss_history.append({"epoch": epoch, "loss": round(float(loss.item()), 4)})

    # Evaluate link prediction MRR and Hits@3
    model.eval()
    ranks = []
    with torch.no_grad():
        all_tails = torch.arange(len(entities))
        for h_i, r_i, t_i in pos_idx:
            h_rep = torch.full((len(entities),), h_i, dtype=torch.long)
            r_rep = torch.full((len(entities),), r_i, dtype=torch.long)
            scores = model.score(h_rep, r_rep, all_tails)
            order = torch.argsort(scores, descending=True).tolist()
            rank = order.index(t_i) + 1
            ranks.append(rank)

    mrr = round(sum(1.0 / r for r in ranks) / len(ranks), 4)
    hits_at_3 = round(sum(1 for r in ranks if r <= 3) / len(ranks), 4)
    hits_at_1 = round(sum(1 for r in ranks if r == 1) / len(ranks), 4)

    ckpt_path = os.path.join(ARTIFACTS_DIR, "kge_transe.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "ent2id": ent2id,
        "rel2id": rel2id,
        "dim": 32,
    }, ckpt_path)

    metrics = {
        "model": "PyTorch TransE Knowledge Graph Embedding (dim=32)",
        "num_entities": len(entities),
        "num_relations": len(relations),
        "num_triples": len(triples),
        "epochs": 200,
        "loss_history": loss_history,
        "link_prediction_mrr": mrr,
        "hits_at_1": hits_at_1,
        "hits_at_3": hits_at_3,
        "artifact_path": "artifacts/kge_transe.pt",
    }
    with open(os.path.join(BENCH_DIR, "kge_training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved {ckpt_path} | MRR={mrr}, Hits@3={hits_at_3}, Final Loss={loss_history[-1]['loss']}")


if __name__ == "__main__":
    main()
