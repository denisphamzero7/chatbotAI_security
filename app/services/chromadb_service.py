import pandas as pd
# Sửa dòng import này
from .model_loader import embedding_model # ✅ ĐÃ SỬA

def find_relevant_data(chroma_client, query: str, collection_name="knowledge_base", max_results=1):
    """
    Tìm kiếm dữ liệu có ngữ nghĩa gần nhất bằng cách truy vấn ChromaDB.
    """
    try:
        collection = chroma_client.get_collection(name=collection_name)
        
        # Vector hóa câu hỏi của người dùng
        query_embedding = embedding_model.encode([query]).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=max_results
        )

        if not results or not results.get('ids') or not results['ids'][0]:
            return pd.DataFrame()

        # Lấy metadata (dữ liệu gốc) từ kết quả và chuyển thành DataFrame
        found_metadatas = results['metadatas'][0]
        return pd.DataFrame.from_records(found_metadatas)

    except Exception as e:
        print(f"Lỗi khi truy vấn ChromaDB: {e}")
        return pd.DataFrame()
