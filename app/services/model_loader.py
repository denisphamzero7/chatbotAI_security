from sentence_transformers import SentenceTransformer

# File này chỉ chứa code để tải model.
print("Đang tải model embedding 'bkai-foundation-models/vietnamese-bi-encoder'...")
embedding_model = SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder')
print("Model embedding đã tải xong!")
