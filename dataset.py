import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path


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

# path_names_list = [ line for line in np.loadtxt('./dataset/annotations/list.txt', dtype=str)]

dataset = np.loadtxt('./dataset/annotations/list.txt', dtype=str)
rows = []
for name, class_id, species, breed in dataset:
    row = {
        'name': name,
        'img_path': f"./dataset/images/{name}.jpg",
        'trimap_path': f"./dataset/annotations/trimap/{name}.png",
        'class_id': int(class_id),
        'species': int(species), #1kot,2 pies
        'breed_id': int(breed)
    }
    xmldata=parseXML(f'./dataset/annotations/xmls/{name}.xml')
    row.update(xmldata or {})
    rows.append(row)

df_dataset = pd.DataFrame(rows)

df_dataset.to_csv('dataset_index.csv')

print(df_dataset.info())