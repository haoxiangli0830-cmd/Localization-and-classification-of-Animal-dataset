# Localization-and-classification-of-Animal-dataset

### Problem
We have have to both classify and locate the boundary box coordinates for 5 different classes, and a box of 4 coordinates.

The output given a test image input should be a class and 4 coordinates specifying the boundary box


### Dataset 
Our dataset consist of 3179 JPEG images from 5 different animals, accompanied by a json file specifying the metadata:
- Classes: dog, bird, cow, cat, horse
- Boundary box: (x_min, y_min, x_max, y_max)

The Json file consist of dictionaries with keys as the corresponding JPEG file name and as values another dict with the class and the bourdary box for that image
- {'2007_000063.jpg', {'class': 'dog', 'bbox': [55, 69, 170, 164]} ...}

Data given by professor as an assignment already cleaned where each image has dimension of (3, 224, 224) - (input channel, height, width)
