from datasets import load_dataset
import os

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))

    dataset = load_dataset(
        
        "GEM/wiki_lingua",
        "ar",
        cache_dir=current_dir,
        trust_remote_code=True
    )

if __name__ == "__main__":
    main()