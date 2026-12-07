# Which clothing categories does an image classifier confuse?

**Tomás Solís**

I trained a convolutional neural network to classify clothing and accessories into ten categories. I wanted to know whether overall accuracy was enough to decide which catalog labels needed a second look. The model correctly classified **9,036 of 10,000 test images (90.36%)**. It recognized **658 of 1,000 shirts (65.8%)**.

## Where the model made mistakes

Of the 1,000 shirts, the model labeled 170 as T-shirts/tops and 66 as pullovers. Coats were the second-hardest category, with 839 correct predictions out of 1,000. I would start a catalog review with shirt and T-shirt labels. Before automating tagging, I would repeat the evaluation on actual product photos. Fashion-MNIST uses 28 × 28 grayscale images.

![Confusion matrix showing true and predicted labels for all ten Fashion-MNIST categories](confusion-matrix.png)

## How I selected the model

I used 48,000 images for training, 12,000 for validation, and 10,000 for testing. I compared a baseline CNN, training and regularization variants, and MobileNetV2. The CNN with dropout and batch normalization had the highest validation accuracy (90.87%). I also used Grad-CAM to explore which parts of an image contributed to a prediction.

[Explore the notebook](fashion-classification.ipynb) · [Open in Google Colab](https://colab.research.google.com/github/tomsolisesp/ecommerce-fashion-classification/blob/main/fashion-classification.ipynb) · [Fashion-MNIST data from Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
