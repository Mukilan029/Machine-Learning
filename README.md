![Machine learning — Project directory](./cover.svg)

Two of these projects start with the same thing, a hand in front of a webcam. [Air Canvas](https://github.com/Mukilan029/Ai-Air-Canvas-) follows a fingertip across frames. [Fingerspelling](https://github.com/Mukilan029/Real-Time-Sign-Language-Detection) uses the shape of the whole hand to predict a letter.

## Project map

| Question | Project | Method |
| :--- | :--- | :--- |
| How do different classifiers behave? | [Notebook collection](https://github.com/Mukilan029/GoogleColab) | Decision trees, nearest neighbours and random forests |
| Can hand gestures control a drawing tool? | [Air Canvas](https://github.com/Mukilan029/Ai-Air-Canvas-) | Hand landmarks and browser graphics |
| Which letter does a hand shape resemble? | [Fingerspelling](https://github.com/Mukilan029/Real-Time-Sign-Language-Detection) | Landmark classification |
| Where does JPEG recompression change an image? | [Image inspection](https://github.com/Mukilan029/Fake-Image-Detection) | Error level analysis and VGG16 |
| How does a model score a short movement sequence? | [Sentinel](https://github.com/Mukilan029/AI-Theft-Detection) | Pose sequences and an LSTM |
| Which documents can a user search? | [Nexus](https://github.com/Mukilan029/NEXUS-Secure-Enterprise-Knowledge-Retrieval) | Embeddings and metadata filters |

For the underlying classification exercises, start with the [Iris decision tree](https://github.com/Mukilan029/GoogleColab/blob/main/Iris%20DT%20Classifier.ipynb). The code and datasets for each project are maintained separately.

## Compare two classifiers locally

[compare_iris.py](compare_iris.py) runs a decision tree and a five-neighbour classifier on the same five folds of the Iris dataset. Each flower appears in the test set once. The scaler learns from the training rows in each fold.

```sh
python -m pip install scikit-learn
python compare_iris.py
python -m unittest test_compare
```

Read each confusion matrix across a row. The diagonal counts correct predictions. Compare the two off-diagonal counts for versicolor and virginica to see which direction the mistakes go.
