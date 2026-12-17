import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path
import torch
from PIL import Image

# CONSTS
IMG_SIZE = 128


def parseXML(path):
    if not Path(path).exists():
        return None

    root = ET.parse(path).getroot()
    obj = root.find('object')
    boundingbox = obj.find('bndbox')
    img_data = {
        'width': int(root.find('size/width').text),
        'height': int(root.find('size/height').text),
        'depth': int(root.find('size/depth').text),
        'segmented': int(root.find('segmented').text),
        'obj_name': obj.find('name').text,
        'pose': obj.find('pose').text,
        'truncated': int(obj.find('truncated').text),
        'occluded': int(obj.find('occluded').text),
        'difficult': int(obj.find('difficult').text),
        'xmin': int(boundingbox.find('xmin').text),
        'ymin': int(boundingbox.find('ymin').text),
        'xmax': int(boundingbox.find('xmax').text),
        'ymax': int(boundingbox.find('ymax').text),
    }
    return img_data

def load_img_pair(img_path, trimap_path, size=IMG_SIZE):
    img = Image.open(img_path).convert('RGB').resize((size,size))
    trimap = Image.open(trimap_path).resize((size,size), resample=Image.NEAREST) # dla masek trzeba resamplować bo inaczej pomylą sie labelki
    return np.array(img), np.array(trimap)

def load_dataset(df):
    images_list, trimap_list = [],[]
    for img, trimap in zip(df.img_path, df.trimap_path):
        image, trimap= load_img_pair(img,trimap)
        images_list.append(image),trimap_list.append(trimap)
    X = torch.from_numpy(np.stack(images_list)).permute(0,3,1,2).float()/255 # potrzeba permutacja bo kanały przed wymiarem obrazu
    y = torch.from_numpy(np.stack(trimap_list)).long()-1 # to int64, podobno crossEnropy chce od 0,1,2 jako klasy i sie wywalało inaczej
    return X,y

def load_values(limit=None, val_split=0.1, test_split=0.1, seed=42):
    df_dataset = pd.read_csv('dataset_index.csv')
    df_dataset = df_dataset.sample(frac=1, random_state=seed).reset_index(drop=True)
    if limit:
        df = df_dataset.head(limit)
        print(df.head())
    else:
        df = df_dataset

    n_test = int(len(df)*test_split)
    n_val = int(len(df)*val_split)

    # na potem polepszyć split bo np może w trainingu nie być równowagi klas bo jest dataset poshufflowany
    test_df = df[:n_test]
    val_df = df[n_test:n_test + n_val]
    train_df = df[n_test + n_val:]

    X_train, y_train = load_dataset(train_df)
    X_test, y_test = load_dataset(test_df)
    X_val, y_val = load_dataset(val_df)

    print(f'train {len(X_train)}| val {len(X_val)}| test {len(X_test)}')
    return X_train, y_train, X_val, y_val, X_test, y_test

def main():
    print("--- prepare dataset for model ---")
    dataset = np.loadtxt('./dataset/annotations/list.txt', dtype=str)
    rows = []
    for name, class_id, species, breed in dataset:
        row = {
            'name': name,
            'img_path': f"./dataset/images/{name}.jpg",
            'trimap_path': f"./dataset/annotations/trimaps/{name}.png",
            'class_id': int(class_id),
            'species': int(species),  # 1kot,2 pies
            'breed_id': int(breed)
        }
        xmldata = parseXML(f'./dataset/annotations/xmls/{name}.xml')
        row.update(xmldata or {})
        rows.append(row)

    df_dataset = pd.DataFrame(rows)
    ok = df_dataset.img_path.map(lambda p: Path(p).exists())
    ok &= df_dataset.trimap_path.map(lambda p: Path(p).exists())  # wywal te których nie ma
    df = df_dataset[ok].reset_index(drop=True)
    df_dataset.to_csv('dataset_index.csv')
if '__main__' == __name__:
    main()
