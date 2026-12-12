# Open-world Text-specified Object Counting

Niki Amini-Naieni¹ · Kiana Amini-Naieni² · Tengda Han¹ · Andrew Zisserman¹

¹ Visual Geometry Group (VGG), University of Oxford, UK  
² University of California, Davis, USA

niki.amini-naieni@eng.ox.ac.uk · kamininaieni@ucdavis.edu · htd@robots.ox.ac.uk · az@robots.ox.ac.uk

[arXiv:2306.01851v2](https://arxiv.org/abs/2306.01851v2) · 15 Sep 2023

## Abstract

Our objective is open-world object counting in images, where the target object class is specified by a text description. To this end, we propose CounTX, a class-agnostic, single-stage model using a transformer decoder counting head on top of pre-trained joint text-image representations. CounTX is able to count the number of instances of any class given only an image and a text description of the target object class, and can be trained end-to-end. In addition to this model, we make the following contributions: (i) we compare the performance of CounTX to prior work on open-world object counting, and show that our approach exceeds the state of the art on all measures on the FSC-147 [29] benchmark for methods that use text to specify the task; (ii) we present and release FSC-147-D, an enhanced version of FSC-147 with text descriptions, so that object classes can be described with more detailed language than their simple class names. FSC-147-D and the code are available at <https://www.robots.ox.ac.uk/~vgg/research/countx/>.

## 1 Introduction

The goal of object counting is to estimate the number of relevant objects in an image. Traditional object counting methods focus on counting objects of a specific class of interest [2, 3, 22, 33]. These techniques are well-suited for solving particular problems, but they cannot operate in open-world settings, where the class of interest is not known beforehand and can be arbitrary.

One approach to open-world object counting is class-agnostic few-shot object counting [20, 35]. In this setting, a user specifies the class of interest at inference time with one or more visual exemplars. These exemplars take the form of bounding boxes over different instances of the object in the image. Although class-agnostic few-shot object counters can be deployed in open-world scenarios, they require a human to provide the visual exemplars during inference. An alternative approach is for the object of interest to be specified by text, rather than by visual exemplars. This is the approach proposed recently by Xu et al. [34], where the objects to be counted can be specified by an arbitrary class name at inference time. This is implemented as a two-stage process where first the text is used to select visual exemplars in the image, and then the counting proceeds using these exemplars as in the standard few-shot setting.

In this paper, we propose CounTX, a single-stage open-world image counting model, where the objects to be counted are specified by a textual description at inference time. CounTX (pronounced “Count-text”) does not use visual exemplars, and can be trained end-to-end. It can count objects of any class, even ones unseen during training. CounTX exceeds the performance of the two-stage approach of [34] on all measures on FSC-147, a standard counting benchmark. Figure 1 shows an example of its use.

![Figure 1](assets/open-world-text-specified-object-counting/figure-01.png)

**Figure 1.** CounTX estimates object counts directly from an image and a response to the question “what object should be counted?”. In this example, two text inputs are used to predict the object counts of different objects in the same image. Note, no visual exemplars are required at any stage.

The key idea is to benefit from the availability of image encoders that have been pre-trained for a joint text-image encoding using large scale image-text paired data, such as CLIP [27]. Taking inspiration from Chang et al. [19], that attention mechanisms can be used to model the similarity between image patches and other inputs, we use a transformer decoder to determine the similarity between the text encoding of the target object description and the spatial map of the image. This generates a density map that is then decoded to the image resolution and used for counting. We also investigate whether it is better to freeze or fine-tune the image or text encoder when training the counting head of the model.

In short, we make three contributions: First, we develop CounTX, an open-world counting model that accepts an image and an arbitrary object class description, and directly uses these inputs to predict the object count. We are the first to tackle this open-world counting problem using a single-stage approach, without relying on an exemplar-based counting model; Second, we augment the FSC-147 [29] dataset with class descriptions and release the modified dataset, FSC-147-D, for future research; Third, we verify the effectiveness of our model and training procedure on the FSC-147 dataset through both quantitative and qualitative results. CounTX significantly improves on both the validation set and the test set performance of [34], the only prior work on open-world text-specified object counting.

## 2 Related Work

**Class-specific Object Counting.** Class-specific object counting focuses on counting objects of a specific category [2, 3, 22, 33]. There are two main approaches to this task: detection-based methods [4, 6, 11] and regression-based methods [1, 2, 5, 14, 15, 21, 33]. While detection-based methods rely on an object detector to produce bounding boxes that can be enumerated to predict the object count, regression-based methods directly map the input image to a continuous scalar estimate of the object count.

**Class-agnostic Object Counting.** The goal of class-agnostic object counting is to count the instances of an arbitrary class in an image given a number of visual exemplars at the time of inference [1, 7, 8, 18, 19, 20, 24, 29, 32, 35, 36]. Class-agnostic object counters require users to provide a positive number of exemplars to specify the class of the object to count. For instance, CounTR uses a two-stream transformer-based architecture to model the similarity between image patches and visual exemplars [19]. While CounTR accepts any number of visual exemplars (zero or more), if the user provides zero exemplars, CounTR will default to counting instances of the dominant class. Although CounTX also uses a two-stream transformer-based architecture, it does not require visual exemplars for class specification. There are also general object counting models that do not use exemplars [10, 28]. However, they do not allow the user to specify the class of interest. Instead, like CounTR with zero exemplars, these algorithms count instances of the dominant class in the image.

**Text-specified Object Counting.** The aim of text-specified object counting is to count objects of an arbitrary class in an image given only the class description. Xu et al. [34] are the first to propose a method for this task. Unlike CounTX, the technique presented by Xu et al. does not produce object counts directly. Instead, it proposes optimal visual exemplars for use by existing class-agnostic object counting networks such as FamNet [29], BMNet [32], BMNet+ [32], and Xu et al.’s own architecture, all already trained with annotated visual exemplars. Xu et al. refer to their method as ‘zero-shot’ as it avoids the user inputting the visual exemplars. In contrast, CounTX eliminates the need for annotated visual exemplars altogether, and also accepts a more detailed specification of the target object to count (rather than simply using a class name).

## 3 Method

We consider the problem of open-world object counting in images, where the target object class is specified by a text description. In this setting, classes unseen during training may be encountered during inference.

### 3.1 Overview

Given a training set $D_{\mathrm{train}} = \{(X_1,t_1,Y_1),\ldots,(X_N,t_N,Y_N)\}$, each $X_i \in \mathbb{R}^{H\times W\times 3}$ is a training image with a tokenized class description $t_i \in \mathbb{R}^n$ and a binary map $Y_i \in \mathbb{R}^{H\times W}$ with a one at the center of each object in $X_i$ described by $t_i$ and zeros at all other entries. As shown in Eq. 1, the entries of $Y_i$ can be summed to obtain the count of objects in $X_i$ described by $t_i$:

$$
\operatorname{Count}(X_i,t_i) = \sum_{p,q}(Y_i)_{p,q} \tag{1}
$$

where $p,q$ specify the pixel index.

Our goal is to develop an open-world object counter and to train it on $D_{\mathrm{train}}$ such that it generalizes well to $D_{\mathrm{test}}$, a held-out test set of images with classes not in $D_{\mathrm{train}}$. To achieve this, we introduce CounTX, a novel transformer-based architecture that directly determines a density map from each input image and class description. This density map can be summed to estimate the object count. In section 3.2, the inspiration for the CounTX architecture is explained, and each of its modules are described in detail. In section 3.3, the motivation and methods used for pre-training and fine-tuning CounTX are outlined.

### 3.2 Architecture

In this section, we describe the CounTX architecture, illustrated in Figure 2. CounTX is inspired by the class-agnostic object counting framework, CounTR, of Chang et al. [19]. Like CounTR, CounTX includes a transformer-based image encoder, $f_{\theta_{\mathrm{ViT}}}$, and a transformer based feature interaction module, $f_\phi$. While the feature interaction module in CounTR is used to mine the similarities between image patches and visual exemplars, the feature interaction module in CounTX is used to mine the similarities between image patches and class descriptions. In this way, CounTX is a natural extension from open-world object counting using image exemplars to open-world object counting using text descriptions.

![Figure 2](assets/open-world-text-specified-object-counting/figure-02.png)

**Figure 2.** The CounTX architecture. The input image and class description are encoded by a vision transformer and a text transformer respectively. The image features are then passed to the feature interaction module to compute the query vectors, and the text feature is passed in to compute the key and value vectors. The output of the feature interaction module is reshaped to a spatial feature map that is upsampled in the decoder module to produce a density map with the same height and width as the input image and entries that sum to the object count.

For an image, $X$, with class description, $t$, an estimate, $\hat y$, of the number of objects described by $t$ in $X$ can be obtained from CounTX as:

$$
\hat Y = f_\psi(f_\phi(f_{\theta_{\mathrm{ViT}}}(X), f_{\theta_{\mathrm{TT}}}(t))) \tag{2}
$$

where $\hat Y$ is the generated density map, with entries that sum to the object count (i.e., $\hat y = \sum_{p,q}(\hat Y)_{p,q}$). Next, we describe each module in equation 2 in detail.

**Image Encoder ($f_{\theta_{\mathrm{ViT}}}$).** For the image encoder, $f_{\theta_{\mathrm{ViT}}}$, the CLIP vision transformer ViT-B-16 [12, 27] is used. This image backbone has been contrastively pretrained with the text encoder, $f_{\theta_{\mathrm{TT}}}$, on image-text pairs in LAION-2B [31]. The ViT-B-16 model has a patch size of 16×16, 12 layers, and a final embedding dimension of 512. Only the patch tokens output by this image encoder are used, and the CLS token is discarded.

**Text Encoder ($f_{\theta_{\mathrm{TT}}}$).** For the text encoder, $f_{\theta_{\mathrm{TT}}}$, the CLIP text transformer [12, 27] contrastively pretrained with the ViT-B-16 image encoder, $f_{\theta_{\mathrm{ViT}}}$, on LAION-2B [31] is used. $f_{\theta_{\mathrm{TT}}}$ has a context length of 77, 12 layers, and a final embedding dimension of 512. While $f_{\theta_{\mathrm{ViT}}}$ transforms each input image into a spatial map of 512-dimensional feature vectors corresponding to the image patches, $f_{\theta_{\mathrm{TT}}}$ transforms a class description into a single 512-dimensional feature vector.

**Feature Interaction Module ($f_\phi$).** To fuse the information captured by the image features $f_{\theta_{\mathrm{ViT}}}(X)$ and the text feature $f_{\theta_{\mathrm{TT}}}(t)$, two transformer decoder layers with embedding dimensions of 512 are used in $f_\phi$. $f_\phi$ uses the image features $f_{\theta_{\mathrm{ViT}}}(X)$ to compute the query vectors and the text feature $f_{\theta_{\mathrm{TT}}}(t)$ to compute the key and value vectors. The cross-attention mechanisms in $f_\phi$ allow the model to leverage any similarities between the image patches and the class description preserved by $f_{\theta_{\mathrm{ViT}}}(X)$ and $f_{\theta_{\mathrm{TT}}}(t)$.

**Decoder ($f_\psi$).** Before being passed to the decoder, $f_\psi$, the output of the feature interaction module, $f_\phi$, is reshaped into a spatial feature map with 512 channels. Each channel is upsampled using bilinear interpolation to 24×24 pixels. The resized maps are then passed through a convolutional layer with 256 filters and upsampled to increase their height and width by a factor of two four times. This progressive four-block convolution and upsampling operation results in a feature map with the same height and width as the input image and 256 channels. These channels are combined into a single-channel density map using a 1 × 1 convolution. This density map is summed to estimate the object count.

### 3.3 Training Procedure

The image and text encoders were pre-trained on abundant image-text pairs using CLIP [27]. Therefore, prior to fine-tuning CounTX on the counting task, the image encoder and the text encoder map the input images and class descriptions to a joint text-image embedding space, aiding the feature interaction module in comparing data from the two modalities. Thus, the image and text encoders are first initialized with their pre-trained weights from CLIP. The text encoder is then frozen, while the image encoder is fine-tuned with the rest of the model on the counting task. As shown in section 4.4, this combination of fine-tuning and freezing the image and text encoders produces the best performance. The augmentation and scalable mosaicing schemes used in [19] are employed during fine-tuning. The mean squared per-pixel error between the predicted density map, $\hat Y$, and the ground truth density map, $Y$, as shown in equation 3, is averaged over all the images in each batch to compute the total loss for optimization.

$$
\mathcal{L}(\hat Y,Y) = \frac{1}{H\times W}\sum_{p,q}\big((\hat Y)_{p,q}-(Y)_{p,q}\big)^2 \tag{3}
$$

## 4 Experiments

### 4.1 Datasets & Metrics

**Datasets.** CounTX is evaluated on FSC-147 [29], a class-agnostic object counting dataset containing 6135 images. The FSC-147 training set contains images from 89 classes, while the validation and test sets each contain images from 29 classes. The classes in the training, validation, and test sets are disjoint, making FSC-147 an open-world dataset. FSC-147 offers three visual exemplars for each image, but CounTX does not use them.

While FSC-147 includes class names, these class names are not natural language responses to the question “what object should be counted?” Furthermore, some of the class names do not accurately describe the object being counted. We construct a set of descriptions from FSC-147 suitable for our setting that transform the FSC-147 class names to responses to the question “what object should be counted?” and correct any mistakes that we find. We name this set of descriptions ‘FSC-147-D’. For instance, the original class name for image 3696.jpg in FSC-147 does not indicate that the pastries, not the candy pieces on top of the pastries, should be counted. The original class name for image 4231.jpg in FSC-147 is incorrect as the cupcakes are supposed to be counted, not the tray holding them. These class names are changed in FSC-147-D as shown in Figure 3.

![Figure 3](assets/open-world-text-specified-object-counting/figure-03.png)

**Figure 3.** Examples of changes made to FSC-147 to construct FSC-147-D, a dataset for the open-world text-specified object counting setting.

In addition to FSC-147, CounTX is evaluated qualitatively on a subset of CountBench [26], a new text-image benchmark with a total of 540 images containing between two to ten instances of a particular object, where each image’s caption reflects this number. CountBench is not a benchmark for text-specified object counting as its captions contain the number of objects to be counted. Thus, for qualitative evaluation, the CountBench captions were replaced with responses to the question “what object should be counted?” For example, the original CountBench caption for the leftmost image in Figure 5 is “a set of six enamelled, gilt silver espresso spoons, tillander, helsinki 1955-56,” which was replaced with “the gilt silver espresso spoons” for the text-specified object counting setting.

**Metrics.** The Mean Absolute Error (MAE) and the Root Mean Squared Error (RMSE) are used to measure the performance of CounTX. The MAE and RMSE are given by:

$$
\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^N |\hat y_i-y_i|,\qquad \mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N(\hat y_i-y_i)^2} \tag{4}
$$

where $N$ is the number of test images, $\hat y_i$ is the predicted count for image $X_i$, and $y_i$ is the ground truth count for image $X_i$.

### 4.2 Implementation

**Training.** Each training image is cropped with a random square window with the same height as the original image and resized to 224×224 pixels. The images are then normalized before being passed through the model. To construct the ground truth density map for each image $X_i$, a Gaussian filter is applied to its corresponding binary map, $Y_i$ in Equation 1, such that the filtered map still sums to the object count. For optimization, the loss defined in Equation 3 averaged over each batch is minimized. Following [19], the density map values are scaled by 60, and errors contributed by pixels at certain positions are dropped with a 20% probability. Scaling by a factor of 60 prevents the model from generating a density map of zeros by increasing the penalty for this solution. CounTX is trained on images from the FSC-147 training set and text descriptions from FSC-147-D. We use the AdamW optimizer with $\beta_1 = 0.9$ and $\beta_2 = 0.95$, a batch size of 8, and a learning rate of $6.25 \times 10^{-6}$ that is warmed up for 10 epochs and then decayed with a half-cycle cosine schedule. The model at the epoch with the smallest mean absolute error on the validation set over 1000 epochs is selected.

**Inference.** Following [19], a square sliding window is scanned over the image with a stride of 128 pixels. As in training, each square sliding window of the image is resized to 224×224 pixels and normalized before being passed through the model. The density map for overlapping regions is computed using the averaging technique in [19].

### 4.3 Comparison to State-of-the-art

CounTX is evaluated on the FSC-147 dataset and compared against 0-shot exemplar-free methods that count instances of the dominant class, 3-shot exemplar-based methods, and text-based methods. As shown in Table 1, CounTX trained on FSC-147-D achieves a new state-of-the-art performance across all measures on FSC-147 for text-specified object counting, significantly outperforming Patch-selection [34], both when evaluating with descriptions from FSC-147-D or with class names from the original FSC-147.

| Method | Year | Published | How to Specify the Class | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RepRPN-Counter [28] | 2022 | ✓ | None | 31.69 | 100.31 | 28.32 | 128.76 |
| RCC [10] | 2022 | ✗ | None | 20.39 | 64.62 | 21.64 | 103.47 |
| CounTR (0-shot) [19] | 2022 | ✓ | None | 17.40 | 70.33 | 14.12 | 108.01 |
| LOCA (0-shot) [7] | 2022 | ✗ | None | 17.43 | 54.96 | 16.22 | 103.96 |
| Patch-selection [34] | 2023 | ✓ | Text (class name) | 26.93 | 88.63 | 22.09 | 115.17 |
| CounTX (FSC-147-D) | 2023 | - | Text (class name) | 17.70 | 63.61 | 15.73 | 106.88 |
| CounTX (FSC-147-D) | 2023 | - | Text (FSC-147-D) | 17.10 | 65.61 | 15.88 | 106.29 |
| CounTR (3-shot) [19] | 2022 | ✓ | 3 Visual Exemplars | 13.13 | 49.83 | 11.95 | 91.23 |
| LOCA (3-shot) [7] | 2022 | ✗ | 3 Visual Exemplars | 10.24 | 32.56 | 10.79 | 56.97 |

**Table 1.** State-of-the-art performance on FSC-147 for exemplar-free, exemplar-based, and text-based methods. Note that CounTX is trained on FSC-147-D, but evaluated under two different settings: specifying classes with class names (from the original FSC-147) or with descriptions (from FSC-147-D). CounTR and LOCA are grayed out because they use visual exemplars, which provide more information than class descriptions.

### 4.4 Ablation Study

**Freezing vs. Fine-tuning.** Different freezing and fine-tuning strategies are compared for both the image encoder and the text encoder. As shown in Table 2, freezing the text encoder and fine-tuning the image encoder on the counting task results in the best performance on FSC-147 across all measures.

| Image Encoder Frozen | Text Encoder Frozen | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | --- | --- | --- | --- | --- |
| Yes | Yes | 37.92 | 103.57 | 37.37 | 130.36 |
| Yes | No | 33.34 | 100.58 | 37.61 | 131.2 |
| No | No | 17.73 | 68.19 | 16.39 | 107.65 |
| No | Yes | 17.10 | 65.61 | 15.88 | 106.29 |

**Table 2.** Performance of different freezing and fine-tuning strategies on FSC-147.

### 4.5 Qualitative Results

**FSC-147 Test Set Image Mosaics.** To verify that CounTX uses the class description to count objects, pairs of images in the FSC-147 test set are stitched together, and CounTX is tasked to predict the counts of different classes in the same mosaicked image. In Figure 4, a few examples of when the model clearly distinguished between classes using the class description are presented.

![Figure 4](assets/open-world-text-specified-object-counting/figure-04.png)

**Figure 4.** Evaluation on composite images. CounTX uses the class description to identify the object to count. This is clear by how the density map highlights only the regions specified by the class description in each example.

**CountBench Density Maps.** To further investigate CounTX’s generalization abilities to images with small numbers of class instances, responses to the question “what object should be counted?” were constructed for a subset of CountBench [26], and CounTX was applied to this subset. A few of the density maps generated by CounTX are included in Figure 5 and more examples appear in the supplementary material.

![Figure 5](assets/open-world-text-specified-object-counting/figure-05.png)

**Figure 5.** Density maps produced by CounTX when applied to the CountBench subset.

**FSC-147 Test Set Density Maps.** In Figure 6, examples of density maps produced by CounTX when applied to the FSC-147 test set are presented. Each density map is overlaid on top of its corresponding image. The class description, predicted count, and ground truth count are also provided.

![Figure 6](assets/open-world-text-specified-object-counting/figure-06.png)

**Figure 6.** Density maps produced by CounTX when applied to the FSC-147 test set.

## 5 Conclusion & Future Work

This paper proposes CounTX, an open-world object counting model that accepts an image and an arbitrary object class description, and directly uses these inputs to predict the object count. The paper also presents FSC-147-D, an augmented version of FSC-147 (a standard benchmark for class-agnostic counting) with class descriptions. Trained on FSC-147-D, CounTX demonstrates state-of-the-art performance across all measures on FSC-147 for methods that use text to specify the class.

It has been mentioned multiple times in the literature [25, 26, 37] that CLIP models, such as the image encoder used for CounTX, lack the spatial awareness needed for tasks such as counting. This is because, during their pre-training, features from CLIP models may not need to capture the rich structural information in images. Therefore, future work would include replacing the image encoder in CounTX with a more generally trained image backbone that also maps images to a joint text-image embedding space. Some possible visual backbones include a LiT DinoV2 image encoder [25, 37], or a LiT vision transformer trained with self-supervised patch reconstruction to improve its spatial awareness. The CounTX framework together with these spatially aware image encoders could be extended to models that answer other visual questions that require an understanding of spatial layout. These might include queries about the area, shape, and structure of objects in a scene.

## Acknowledgement

The authors would like to thank Chang Liu for his extensive support of the CounTR implementation, and Weidi Xie for insightful discussions. T. Han would like to thank Yuki M Asano and Lukas Knobel for helpful discussions. This research is funded by an AWS Studentship, the Reuben Foundation, the AIMS CDT program at the University of Oxford, EPSRC Programme Grant VisualAI EP/T028572/1, and a Royal Society Research Professorship RP\R1\191132.

## Appendix

Section A describes additional implementation details about the CounTX training algorithm. Section B presents and analyzes CounTX’s performance on additional datasets. Section C compares the quality of different frozen image encoder backbones for the counting task. Further information about FSC-147-D is provided in section D. Section E illustrates additional density maps generated by CounTX to supplement the images already included in the paper. Finally, section F discusses known weaknesses of CounTX to be improved on in future work.

### A Additional Training Implementation Details

In this section, additional implementation details about the CounTX augmentation scheme and the construction of the ground truth density maps are discussed. During training, images are augmented with a probability of $\frac{2}{5}$. If augmentation is applied, either the augmentation pipeline presented in Table 3 is used with a probability of $\frac{3}{8}$, or a scalable mosaicking scheme is employed with a probability of $\frac{5}{8}$. For the scalable mosaicking scheme, if an image contains greater than or equal to seventy objects to be counted, the same image is cropped four times to create the mosaicked image. Otherwise, four different training images are used. Cropping and combining the same image means the number of objects can be increased. Cropping and combining four different images teaches the model to distinguish between different semantic categories using the text descriptions. α-channel blending is applied to soften the sharp borders between the four different crops in the mosaicked image. These augmentation techniques were adopted from CounTR [19], which can be referenced for further details. To construct the ground truth density maps, the provided annotations with ones at the centers of the objects to be counted and zeros elsewhere were filtered with a Gaussian kernel with x and y standard deviations of one and a radius of four.

| Augmentation | Settings |
| --- | --- |
| Gaussian Noise | mean: 0<br>standard deviation: 0.1 |
| Color Jitter | brightness factor: 0.25<br>contrast factor: 0.15<br>saturation factor: 0.15<br>hue factor: 0.15 |
| Gaussian Blur | kernel size: (7, 9)<br>standard deviation: sampled uniformly from [0.1,2] |
| Random Affine | rotation: sampled uniformly from [−15°,15°]<br>scale factor: sampled uniformly from [0.8,1.2]<br>translation factor (x, y): sampled uniformly from [−0.2,0.2]×[−0.2,0.2]<br>shear (x, y): sampled uniformly from [−10°,10°]×[−10°,10°] |
| Horizontal Flip | horizontally flipped with probability 1/2 |

**Table 3.** CounTX augmentation pipeline. The augmentations are applied during training with a probability of $\frac{3}{20}$ in the top-to-bottom order of the rows in the table.

### B Additional Experiments on Other Datasets

#### B.1 Val-COCO & Test-COCO

A straightforward approach to object counting is to enumerate all the class instances produced by pre-trained object detectors such as RetinaNet [17] and Faster-RCNN [30] or by an instance segmentation model such as Mask-RCNN [9]. Therefore, it is instructive to investigate how CounTX performs compared to these models. However, unlike CounTX, RetinaNet, Faster-RCNN, and Mask-RCNN are closed-set methods and, thus, are limited to counting instances of classes they were trained on. On the other hand, CounTX is an open-set model and, as a result, can count instances of arbitrary classes.

The FSC-147 [29] dataset provides Val-COCO and Test-COCO, image subsets of the COCO [16] dataset. RetinaNet, Faster-RCNN, and Mask-RCNN have been trained to categorize objects into the classes present in these subsets. As a result, CounTX was evaluated against these methods using Val-COCO and Test-COCO. As shown in table 4, CounTX per-forms better than all three closed-set methods and the class-agnostic counting model FamNet. However, unlike FamNet, CounTX does not require any visual exemplars for inference.

| Method | Method Type | How to Specify the Class | Val-COCO MAE | Val-COCO RMSE | Test-COCO MAE | Test-COCO RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| RetinaNet [17] | Closed-set | Text (class name) | 63.57 | 174.36 | 52.67 | 85.86 |
| Faster-RCNN [30] | Closed-set | Text (class name) | 52.79 | 172.46 | 36.20 | 79.59 |
| Mask-RCNN [9] | Closed-set | Text (class name) | 52.51 | 172.21 | 35.56 | 80.00 |
| CounTX (FSC-147-D) | Open-set | Text (FSC-147-D) | 29.39 | 101.56 | 12.15 | 25.49 |
| FamNet [29] | Open-set | Visual Exemplars | 39.82 | 108.13 | 22.76 | 45.92 |
| BMNet+ [32] | Open-set | Visual Exemplars | 26.55 | 93.63 | 12.38 | 24.76 |
| CounTR [19] | Open-set | Visual Exemplars | 24.66 | 83.84 | 10.89 | 31.11 |
| LOCA [7] | Open-set | Visual Exemplars | 16.86 | 53.22 | 10.73 | 31.31 |

**Table 4.** Performance of closed-set and open-set models on the Val-COCO and Test-COCO subsets of COCO [16] and FSC-147 [29]. Methods in the bottom four rows are grayed out because they use visual exemplars, which provide more information than class descriptions.

#### B.2 CARPK

CounTX is evaluated quantitatively and qualitatively on the CARPK [17] dataset to demonstrate its ability to generalize to datasets other than FSC-147 [29]. The CARPK dataset for counting cars contains overhead images of parking lots captured by drone cameras. The CARPK training set includes 989 images, and the CARPK test set includes 459 images. CARPK contains photos of 90,000 cars altogether.

CounTX was trained and evaluated in multiple settings for CARPK [17] as shown in Table 5. For the fifth and sixth rows in Table 5, CounTX was trained on FSC-147 [29] and evaluated on the CARPK test set. For the seventh and eight rows in Table 5, CounTX was jointly trained on data from FSC-147 and CARPK and evaluated on the CARPK test set. Specifically, during joint training, each batch was constructed from data from either FSC-147 or CARPK. The batches were composed and shuffled randomly, and augmentation was only applied to data from FSC-147. Table 5 illustrates CounTX’s performance using different potential responses to the query “what object should be counted” for CARPK, as indicated by the third column.

| Method | Method Type | How to Specify the Class | CARPK MAE | CARPK RMSE |
| --- | --- | --- | --- | --- |
| Faster-RCNN [30] | Closed-set | Text (class “car”) | 39.88 | 47.67 |
| One-look Regression* [23] | Closed-set | Text (class “car”) | 21.88 | 36.73 |
| RetinaNet [17] | Closed-set | Text (class “car”) | 16.62 | 22.30 |
| HLCNN* [13] | Closed-set | Text (class “car”) | 2.12 | 3.02 |
| CounTX (FSC-147) | Open-set | Text (description “cars”) | 11.72 | 14.86 |
| CounTX (FSC-147) | Open-set | Text (description “car”) | 11.64 | 14.85 |
| CounTX (FSC-147 & CARPK) | Open-set | Text (description “cars”) | 8.89 | 11.42 |
| CounTX (FSC-147 & CARPK) | Open-set | Text (description “the cars”) | 8.13 | 10.87 |
| FamNet (CARPK) [29] | Open-set | Visual Exemplars | 18.19 | 33.66 |
| CounTR (FSC-147 & CARPK) [19] | Open-set | Visual Exemplars | 5.75 | 7.45 |
| SAFECount (FSC-147 & CARPK) [36] | Open-set | Visual Exemplars | 5.33 | 7.04 |

**Table 5.** Performance of closed-set and open-set models on the CARPK [17] dataset. Methods in the bottom three rows are grayed out because they use visual exemplars, which provide more information than class descriptions. Methods with asterisks were trained specifically for car counting, while other methods can count objects of other classes as well.

As shown in Table 5, CounTX performs competitively compared to closed-set counting methods on CARPK [17]. Methods with asterisks in Table 5 were trained specifically for car detection, while the other closed-set methods can count instances of other classes. With and without being trained on data in CARPK, CounTX performs better than the few-shot class-agnostic counting method FamNet [29] trained on data from CARPK. It is interesting to consider whether training FamNet on CARPK damages its performance on FSC-147 [29] significantly. Similarly, the fine-tuning of models such as CounTR [19] and SAFECount [36] could cause them to lose their generality. The joint training procedure for CounTX avoids this issue by ensuring that the model performs well on both FSC-147 and CARPK during the final optimization process. The performance of CounTR and SAFECount pre-trained on FSC-147 and then fine-tuned on CARPK is shown in the bottom two rows of Table 5. Figure 7 illustrates the effectiveness and generality of CounTX trained only on data from FSC-147 and evaluated on the CARPK test set.

![Figure 7](assets/open-world-text-specified-object-counting/figure-07.png)

**Figure 7.** Density maps produced by CounTX, trained on FSC-147 [29], when applied to the CARPK [17] test set with no fine-tuning.

### C Additional Ablation Study: Image Encoder Backbones

To measure the quality of different image features for object counting, three different CLIP image encoder backbones were frozen and used to train CounTX with visual exemplars instead of text. The CounTX text encoder was replaced with the exemplar encoder (4 convolutional layers followed by global average pooling) from CounTR [19]. The training and inference procedures from CounTR were also adopted. As shown in Table 6, compared to the other two CLIP models, the image encoder used in the main paper for CounTX, ViT-B-16, performs competitively on FSC-147 [29].

The image encoder from CounTR [19] (pre-trained on ImageNet and then with self-supervised patch reconstruction on FSC-147 [29]) was also frozen and evaluated. It has been mentioned multiple times in the literature [25, 37] that CLIP image encoders may not provide as rich spatial features out-of-the-box as other more generally trained image backbones. This point is consistent with the results in Table 6, as the frozen CounTR image encoder, pre-trained with self-supervision, performs generally better than all three CLIP image encoders on FSC-147. However, the CounTR image encoder backbone does not have an available joint text-image embedding space as the CLIP image encoder backbones do.

| Image Encoder Backbone | Pre-training Method | Embedding Dimension | Spatial Feature Map Shape | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CounTR [19] | ImageNet and SSL | 512 | 24×24 | 15.53 | 53.01 | 14.93 | 94.38 |
| RN50x16 [12] | YFCC100M Subset [27] | 768 | 12×12 | 32.84 | 98.37 | 26.96 | 100.31 |
| ViT-L-14-336 [12] | YFCC100M Subset [27] | 768 | 24×24 | 27.35 | 81.73 | 22.72 | 96.34 |
| ViT-B-16 [12] | LAION-2B [31] | 512 | 14×14 | 26.37 | 71.28 | 24.96 | 91.64 |

**Table 6.** Performance of different frozen image encoder backbones on the FSC-147 [29] 3-shot visual exemplar counting task. The last three rows contain data from CLIP image encoder backbones, while the first row contains data from the CounTR image encoder backbone. SSL stands for self-supervised learning.

### D Details of the FSC-147-D Dataset

The file FSC-147-D.json contains the FSC-147-D dataset with class descriptions for the images in FSC-147 [29]. FSC-147-D.json is available at <https://www.robots.ox.ac.uk/~vgg/research/countx/>. While FSC-147 provides class names, FSC-147-D contains responses to the query “what object should be counted?” 92.4% of the class descriptions in FSC-147-D (5668 class descriptions) are the class names in FSC-147 with “the” prepended to them. The remaining 7.6% of the class names in FSC-147 (467 class names) required more complex rephrasing to convert them to class descriptions in FSC-147-D. Figure 8 illustrates the distribution of the number of words for the class names in FSC-147 and the distribution of the number of words for the class descriptions in FSC-147-D.

![Figure 8](assets/open-world-text-specified-object-counting/figure-08.png)

**Figure 8.** Histograms of the number of words in the class names for FSC-147 (left) and the number of words in the responses to the question “what object should be counted?” for FSC-147-D (right). The histograms show that the class descriptions in FSC-147-D are more prolific than the class names in FSC-147.

### E Additional Counting Image Examples

#### E.1 FSC-147

This section presents and comments on additional density maps produced by CounTX when applied to the FSC-147 [29] test set. Results are shown in Figure 9. More examples can be viewed at <https://www.robots.ox.ac.uk/~vgg/research/countx/>.

![Figure 9](assets/open-world-text-specified-object-counting/figure-09.png)

**Figure 9.** Density maps produced by CounTX when applied to the FSC-147 [29] test set. CounTX is able to count the hot air balloons in the rightmost image in the top row despite how small they are. CounTX also correctly counts only the carrom board pieces and excludes the extraneous circular objects in the leftmost image in the third row. Despite the variance in the color and shape of the stamps, CounTX counts them.

#### E.2 CountBench

Text descriptions were created for a subset of CountBench [26]. These descriptions are more detailed and longer in general than the descriptions in FSC-147-D. CountBench also only contains images with at most 10 objects. On the other hand, images in FSC-147 [29] contain at minimum 7 objects and at most 3731 objects with an average of 56 objects per image. Therefore, it is interesting to investigate how CounTX performs on the CountBench subset given that CounTX has never been trained on images with under 7 objects. In this section, qualitative examples are provided and commented on from such an investigation. Results are shown in Figure 10. More examples can be viewed at <https://www.robots.ox.ac.uk/~vgg/research/countx/>.

![Figure 10](assets/open-world-text-specified-object-counting/figure-10.png)

**Figure 10.** Density maps produced by CounTX when applied to the CountBench [26] subset. Even though CounTX was never trained to count people, it can count the women in the leftmost image in the top row and the men in the third image in the third row. CounTX estimates that there are almost exactly 2 men in the third image in the third row, even though no image in FSC-147 [29], the dataset CounTX was trained on, has under 7 objects. The class descriptions in FSC-147-D are very simple compared to the long and detailed description of the bell peppers in the third row. Despite this, CounTX provides a reasonable estimate for the count of the bell pepper halves given this long description.

### F Limitations

In this section, two weaknesses of CounTX will be discussed. CounTX struggles when an object is self-similar. Instead of counting each self-similar object as a whole, CounTX might double count by placing a dot on each similar component in the density map. For example, a typical pair of sunglasses is self-similar because it is composed of two similar lenses. As shown in Figure 11, instead of counting each pair of lenses as a whole object, CounTX might count each lens in the pair as an individual object. If visual exemplars were available, the final count could be calibrated by dividing the estimated count by the average sum of the density map at each exemplar region. However, this is not currently possible with only text descriptions. Secondly, CounTX struggles to understand inter-object relationships. These weaknesses are illustrated and discussed in Figure 11.

![Figure 11](assets/open-world-text-specified-object-counting/figure-11.png)

**Figure 11.** CounTX struggles to count self-similar objects. Instead of placing a dot on each pair of sunglasses in the density maps for the first image (from FSC-147 [29]) and the third image (from CountBench [26]), CounTX places a dot on each lens. This is why the estimated counts for these images are almost double the ground truth counts. Following this pattern, CounTX places a dot on each butterfly wing in the density map for the second image from CountBench above. This results in an estimated count that is almost twice the ground truth count. CounTX also struggles with inter-object relationships. This weakness surfaces when evaluating CounTX qualitatively on the CountBench subset as the text descriptions for images in the CountBench subset are more nuanced than the descriptions in FSC-147-D. In the rightmost image above from CountBench, CounTX incorrectly attempts to count all the cats in the image, real and illustrated, instead of just the real cats staring at the sign with an illustrated cat.
