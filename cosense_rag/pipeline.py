from cosense_rag.run import (
    build_qa_chain_with_rewrite,
    build_retriever,
    convert_titles_angle_brackets,
    create_chunks_from_source_docs,
    define_llm,
    get_prompt_for_better_output,
    get_titles_and_source_urls,
    load_and_sync_vectorstore,
    rewrite_output_with_llm,
    save_results,
)


class RAGPipeline:
    """重い初期化は __init__ で一度だけ行う"""

    def __init__(
        self,
        *,
        jsonl_path: str,
        db_dir: str,
        model_name: str,
        save_dir: str | None = "./tmp/results",
        api_keys: str | None = None,
    ):
        # --- #1〜#4 を丸ごと実行 ---------------------------------
        chunks = create_chunks_from_source_docs(jsonl_path)
        vectordb = load_and_sync_vectorstore(chunks, db_dir)
        self.retriever = build_retriever(vectordb, chunks)
        self.model_name = model_name
        if api_keys:
            self.llm = define_llm(model_name, api_keys)
            self.qa_chain = build_qa_chain_with_rewrite(self.retriever, self.llm)
        self.save_dir = save_dir
        print("✅ RAG の実行準備 (DBの読み込み, Modelのロード) が完了しました！")

    # --------------------------------------------------------------
    def answer(
        self, query: str, save_dir: str | None = None, api_keys: str | None = None
    ) -> str:
        """#5〜#7 だけを実行して最終回答を返す"""
        if api_keys:
            self.llm = define_llm(self.model_name, api_keys)
            self.qa_chain = build_qa_chain_with_rewrite(self.retriever, self.llm)
        result = self.qa_chain.invoke({"question": query}, return_only_outputs=True)
        titles, urls = get_titles_and_source_urls(result["source_documents"])
        prompt = get_prompt_for_better_output(query, result["answer"], titles, urls)
        rewrited = rewrite_output_with_llm(prompt, self.llm)
        rewrited = convert_titles_angle_brackets(rewrited)

        save_results(
            query, result, titles, urls, prompt, rewrited, save_dir or self.save_dir
        )
        return rewrited
