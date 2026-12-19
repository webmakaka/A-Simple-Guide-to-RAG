from typing import Optional
from langchain.evaluation import load_evaluator
from langchain.smith import RunEvalConfig
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langsmith.evaluation.evaluator import EvaluationResult, RunEvaluator
from langsmith.schemas import Example, Run

try:
    from langchain.schema.language_model import BaseLanguageModel
except ImportError:
    from langchain_core.language_models import BaseLanguageModel


class FaithfulnessEvaluator(RunEvaluator):
    def __init__(self, llm: Optional[BaseLanguageModel] = None):
        self.evaluator = load_evaluator(
            "labeled_score_string",
            criteria={
                "faithfulness": "Score 1: Contradicts docs. Score 5: Mostly aligned with extra info. Score 10: Fully entailed by reference docs."
            },
            llm=llm,
            normalize_by=10,
        )

    @staticmethod
    def _get_retrieved_docs(run: Run) -> str:
        runs = [run]
        while runs:
            current = runs.pop()
            if current.run_type == "retriever" and current.outputs:
                docs = current.outputs.get("documents") or current.outputs.get("retrieved_contexts") or ""
                return str(docs)
            if current.child_runs:
                runs.extend(current.child_runs[::-1])
        return ""

    def evaluate_run(self, run: Run, example: Optional[Example] = None) -> EvaluationResult:
        try:
            docs_string = f"Reference docs:\n<DOCS>\n{self._get_retrieved_docs(run)}\n</DOCS>\n\n"
            inputs = run.inputs or {}
            input_query = inputs.get("Question") or inputs.get("query") or inputs.get("user_input") or next(iter(inputs.values()), "")
            outputs = run.outputs or {}
            prediction = next(iter(outputs.values())) if len(outputs) == 1 else (outputs.get("output") or outputs.get("response") or "")
            
            result = self.evaluator.evaluate_strings(input=input_query, prediction=prediction, reference=docs_string)
            return EvaluationResult(**{"key": "faithfulness", "comment": result.get("reasoning"), **result})
        except Exception as e:
            return EvaluationResult(key="faithfulness", score=None, comment=repr(e))


class Qwen3Embeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        query_with_instruction = f"Инструкция: Учитывая поисковый запрос, найди релевантные отрывки, которые отвечают на этот запрос\nЗапрос: {text}"
        return super().embed_query(query_with_instruction)


def get_eval_config(model_name: str = "qwen3:1.7b") -> RunEvalConfig:
    embeddings = Qwen3Embeddings(
        model_name="Qwen/Qwen3-Embedding-0.6B",
        show_progress=False,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    eval_llm = ChatOllama(model=model_name, temperature=0, reasoning=False, num_ctx=4096)
    return RunEvalConfig(
        evaluators=[
            RunEvalConfig.LabeledScoreString(
                criteria={"accuracy": "Score 1: Incorrect. Score 10: Correct and aligns with reference document."},
                llm=eval_llm,
                normalize_by=10.0,
            ),
            RunEvalConfig.EmbeddingDistance(embeddings=embeddings),
        ],
        custom_evaluators=[FaithfulnessEvaluator(llm=eval_llm)],
    )
