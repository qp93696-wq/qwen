from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.settings import _Settings as Settings
import os


def main() -> None:
    # 基于脚本目录定位数据与持久化目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "data", "龙族.txt")
    persist_dir = os.path.join(script_dir, "rag_storage")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到知识库文件: {data_path}")

    print("正在读取知识库文本...")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    documents = [Document(text=text)]

    # 使用BAAI/bge-small-zh-v1.5中文向量模型
    print("使用中文向量模型: BAAI/bge-small-zh-v1.5")
    embedding_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-zh-v1.5",
        cache_folder="./embedding_cache"
    )

    # 中文友好的切分：按句子/换行切小块
    splitter = SentenceSplitter(chunk_size=256, chunk_overlap=64, separator="[。！？\n]")

    # 应用全局设置（用于 from_documents 的内部流程）
    Settings.embed_model = embedding_model
    Settings.node_parser = splitter

    print("正在构建向量索引并持久化...")
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=persist_dir)
    print(f"索引已保存至: {persist_dir}")


if __name__ == "__main__":
    main()


