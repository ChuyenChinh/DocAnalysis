from datasets import load_dataset
from itertools import islice
from tqdm import tqdm
import os
import sys
import json
import argparse
import shutil

# python3 scripts/load_dataset.py --train-samples TRAIN_SAMPLES --val-samples VAL_SAMPLES

def stream_split_to_coco(hf_split : str, out_split_name : str , max_samples : int, out_dir : str):
    """
    hf_split : Split name in Hugging Face dataset : https://huggingface.co/datasets/creative-graphic-design/PubLayNet (train/validation/test)
    
    out_split: split name in local (train/val/test)
    max_samples : number of samples in each split
    out_dir : output directory. Default: "data/raw/publaynet"
    """
    
    dataset = load_dataset("creative-graphic-design/PubLayNet",split=hf_split,streaming=True)
    sliced_item  = islice(dataset,max_samples)
    
    coco_images = []
    coco_annotations = []
    coco_categories = [ {"id": 1, "name": "text"},
                        {"id": 2, "name": "title"},
                        {"id": 3, "name": "list"},
                        {"id": 4, "name": "table"},
                        {"id": 5, "name": "figure"}]
    coco_json = {}
    
    
    img_dir = os.path.join(out_dir,"images",out_split_name)
    if os.path.exists(img_dir): # Delete all old images before downloading new ones
        shutil.rmtree(img_dir)
    os.makedirs(img_dir,exist_ok=True)
        
    for item in tqdm(sliced_item,total=max_samples,desc="Downloading dataset"):
        img_saved_pth = os.path.join(img_dir,item["file_name"])
        img = item["image"].convert("RGB")
        img.save(img_saved_pth)

        
        coco_images.append({"id" : int(item["image_id"]),
                            "file_name" : item["file_name"],
                            "width" : int(item["width"]),
                            "height" : int(item["height"])})
        
        anns = item["annotations"]
        for element in zip(anns["annotation_id"],anns["bbox"],anns["category_id"],anns["area"],anns["iscrowd"],anns["category"]):
            coco_annotations.append({"id" : int(element[0]),
                                     "image_id" : int(item["image_id"]),
                                     "bbox" : [float(x) for x in element[1]],
                                     "category_id": int(element[2]),
                                     "area" : float(element[3]),
                                     "iscrowd" : int(bool(element[4]))
                                     })
        
        
    coco_json['images'] = coco_images
    coco_json['annotations'] = coco_annotations
    coco_json['categories'] = coco_categories
    
    json_saved_path = os.path.join(out_dir,f"{out_split_name}.json")
    with open(json_saved_path,"w",encoding="utf-8") as f:
        json.dump(coco_json,f,indent=2)
            
def parse_args():
    parser = argparse.ArgumentParser(description="Stream PubLayNet subset from HuggingFace to COCO format.")
    parser.add_argument("--out-dir", type=str, default="data/raw/publaynet", help="Output root directory")
    parser.add_argument("--train-samples", type=int, default=50, help="Number of train pages to stream (0 to skip)")
    parser.add_argument("--val-samples", type=int, default=30, help="Number of validation pages to stream (0 to skip)")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if args.train_samples > 0:
        stream_split_to_coco("train", "train", args.train_samples, args.out_dir)
    if args.val_samples > 0:
        stream_split_to_coco("validation", "val", args.val_samples, args.out_dir)
    print("All splits written", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    if "ipykernel" not in sys.modules:  
        os._exit(0)  