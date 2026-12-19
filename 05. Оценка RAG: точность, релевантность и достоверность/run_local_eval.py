import json
from types import SimpleNamespace

from langchain.evaluation import load_evaluator
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

from evaluators import get_eval_config

cfg = get_eval_config()
acc_cfg, dist_cfg = cfg.evaluators

accuracy_eval = load_evaluator(
    "labeled_score_string",
    criteria=acc_cfg.criteria,
    llm=acc_cfg.llm,
    normalize_by=acc_cfg.normalize_by,
)
distance_eval = load_evaluator(
    "embedding_distance",
    embeddings=dist_cfg.embeddings,
)
faithfulness_eval = cfg.custom_evaluators[0]

embeddings = dist_cfg.embeddings
db = FAISS.load_local(
    folder_path="../data",
    index_name="faiss_index_qwen3",
    embeddings=embeddings,
    allow_dangerous_deserialization=True,
)
rag_llm = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    reasoning=False,
    num_ctx=2048,
)


def run_rag(query: str) -> tuple[list[str], str]:
    retrieved_docs = db.similarity_search(query, k=3)
    chunks = [doc.page_content for doc in retrieved_docs]
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "Используя приведенный ниже контекст, ответь на вопрос.\n"
        f"Вопрос: {query}\n"
        f"Контекст: {context}\n"
        "Помни, что отвечать нужно только на основе предоставленного контекста, не используя никакие другие источники.\n"
        "Если на вопрос невозможно ответить исходя из предоставленного контекста, скажи «Я не знаю»."
    )
    answer = rag_llm.invoke([("human", prompt)]).content
    return chunks, answer


test_set = [
    {
        "question": "Где пройдет чемпионат мира по футболу 2026 года?",
        "reference": "Чемпионат мира по футболу 2026 года пройдет в США, Канаде и Мексике.",
    }
]

for item in test_set:
    chunks, prediction = run_rag(item["question"])
    acc = accuracy_eval.evaluate_strings(
        input=item["question"],
        prediction=prediction,
        reference=item["reference"],
    )
    dist = distance_eval.evaluate_strings(
        prediction=prediction,
        reference=item["reference"],
    )
    fake_run = SimpleNamespace(
        run_type="retriever",
        inputs={"Question": item["question"]},
        outputs={"documents": chunks, "output": prediction},
        child_runs=[],
    )
    faith = faithfulness_eval.evaluate_run(fake_run)
    report = {
        "question": item["question"],
        "prediction": prediction,
        "reference": item["reference"],
        "docs_preview": [c[:150] for c in chunks],
        "accuracy": acc.get("score"),
        "accuracy_reasoning": acc.get("reasoning"),
        "embedding_distance": dist.get("score"),
        "faithfulness": faith.score,
        "faithfulness_reasoning": faith.comment,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
