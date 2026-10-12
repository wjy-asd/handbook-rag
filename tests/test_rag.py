from src.rag_chain import RAGChain

if __name__ == "__main__":
    # 初始化RAG
    rag = RAGChain(
        collection_name="student_handbook",
        persist_directory="./artifacts/vector_db",
        llm_model="qwen2.5:7b-instruct-q4_K_M",
        ollama_url="http://localhost:11434"
    )
    # 测试提问（用学生手册真实业务问题）
    test_question = "怎么转专业？"
    result = rag.query(question=test_question, top_k=5)

    print("==== 用户提问 ====")
    print(result["question"])
    print("==== AI回答 ====")
    print(result["answer"])
    print("==== 检索来源 ====")
    for idx, src in enumerate(result["sources"]):
        print(f"【来源{idx+1}】元数据：{src['metadata']}，相似度距离：{src['distance']:.4f}")
