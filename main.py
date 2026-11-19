"""Local CLI against real Bedrock: python main.py "your question" """
import sys

sys.path.insert(0, "app")
import rag

if __name__ == "__main__":
    print(rag.ask(" ".join(sys.argv[1:]) or "What can you do?", "local"))
