如何实现人脸表情检测/识别分类项目+UI界面+cnn网络 对7种表情进行识别  实现一个基于深度学习的人脸表情识别系统

@[toc]

人脸表情检测/识别分类项目--UI界面-cnn网络![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0cc126920c584a48bc00ee282f885ecb.png)


【网络】深度学习CNN网络 mini-xception网络
【环境】python>=3.5 tensorflow2 opencv pyqt5

【类别】对7种表情检测：anger；disgust；fear；happy；normal；sad；surprised![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f9cd2cd4facd475faaf1f9b82fa738a8.png)


要实现一个基于深度学习的人脸表情识别系统，且使用PyQt5创建用户界面，按照以下步骤进行：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28fd7f37b6be440ebcabd5d5e87d3b4d.png)


### 1. 环境设置

确保你的环境中安装了必要的依赖项：

#### 安装依赖

在开发阶段，你需要一个Python环境来安装必要的依赖项。创建一个`requirements.txt`文件记录项目所需的依赖项：

```bash
tensorflow>=2.6.0
opencv-python-headless>=4.5.5
PyQt5>=5.15.2
```

然后运行以下命令来安装依赖：

```bash
pip install -r requirements.txt
```

### 2. 数据准备

假设你已经有了FER2013数据集。如果没有，可以从[Kaggle](https://www.kaggle.com/datasets/siddheshpimparkar/face-expression-recognition-dataset)下载。

### 3. 模型训练

我们将使用TensorFlow和Keras API来构建并训练一个Mini-Xception网络模型。

#### 编写`train_model.py`

```python
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# 设置路径
train_dir = 'fer2013/train'
validation_dir = 'fer2013/validation'

# 图像生成器
train_datagen = ImageDataGenerator(rescale=1./255)
validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(train_dir, target_size=(48, 48), batch_size=32, class_mode='categorical')
validation_generator = validation_datagen.flow_from_directory(validation_dir, target_size=(48, 48), batch_size=32, class_mode='categorical')

# 构建Mini-Xception模型
def mini_xception_model(input_shape):
    model = Sequential()
    model.add(Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))  # 7 classes: anger, disgust, fear, happy, normal, sad, surprised
    return model

model = mini_xception_model((48, 48, 1))  # Grayscale images
model.compile(optimizer=Adam(lr=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

history = model.fit(train_generator, steps_per_epoch=len(train_generator), epochs=50, validation_data=validation_generator, validation_steps=len(validation_generator))

model.save('mini_xception_face_expression.h5')
```

### 4. 创建PyQt5用户界面

接下来，我们将编写代码来集成训练好的模型与PyQt5以实现用户界面。

#### 编写`main.py`

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QFileDialog, QLabel, QVBoxLayout, QWidget
from PyQt5.QtGui import QPixmap
import cv2
import numpy as np
from tensorflow.keras.models import load_model

class FaceExpressionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = load_model('mini_xception_face_expression.h5')

    def initUI(self):
        self.setWindowTitle('人脸表情识别系统')
        self.setGeometry(100, 100, 800, 600)

        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)

        btn_image = QPushButton('上传图像', self)
        btn_image.clicked.connect(self.openImage)

        btn_detect = QPushButton('开始检测', self)
        btn_detect.clicked.connect(self.detectExpression)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addWidget(btn_image)
        layout.addWidget(btn_detect)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def openImage(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            img = cv2.imread(file_name)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            height, width, channel = img.shape
            bytes_per_line = 3 * width
            q_img = QPixmap.fromImage(QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped())
            self.image_label.setPixmap(q_img)

    def detectExpression(self):
        img = cv2.imread(self.image_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (48, 48))
        img_array = np.expand_dims(img, axis=0)
        img_array = np.expand_dims(img_array, axis=-1)
        
        prediction = self.model.predict(img_array)
        label_index = np.argmax(prediction)
        labels = ['anger', 'disgust', 'fear', 'happy', 'normal', 'sad', 'surprised']
        label = labels[label_index]

        result_img = cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        height, width = result_img.shape
        bytes_per_line = width
        q_img = QPixmap.fromImage(QImage(result_img.data, width, height, bytes_per_line, QImage.Format_Grayscale8).rgbSwapped())
        self.image_label.setPixmap(q_img)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = FaceExpressionApp()
    ex.show()
    sys.exit(app.exec_())
```

### 解释

- **初始化CNN模型**：通过`load_model`加载预训练的Mini-Xception模型。
- **创建PyQt5界面**：
  - 使用`QMainWindow`和`QWidget`构建主窗口和布局。
  - 添加按钮用于选择图片，并显示检测结果。
- **处理图片**：
  - 当用户选择一张图片时，调整图片大小到模型输入尺寸（48x48），并进行预测。
  - 根据预测结果在图片上绘制类别标签，并显示在界面上。

### 运行项目

确保所有依赖项已正确安装后，你可以运行上述脚本：

```bash
python main.py
```

### 增加视频支持

为了增加对视频的支持，可以在界面中添加相应的按钮，并编写对应的处理逻辑。

#### 添加视频功能

```python
def openVideo(self):
    options = QFileDialog.Options()
    file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
    if file_name:
        self.detectVideo(file_name)

def detectVideo(self, video_path):
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.resize(gray_frame, (48, 48))
        img_array = np.expand_dims(gray_frame, axis=0)
        img_array = np.expand_dims(img_array, axis=-1)
        
        prediction = self.model.predict(img_array)
        label_index = np.argmax(prediction)
        labels = ['anger', 'disgust', 'fear', 'happy', 'normal', 'sad', 'surprised']
        label = labels[label_index]
        
        result_frame = cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.imshow('Video Detection', result_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
```

以上步骤提供了一个完整的指南，帮助你在本地实现一个基于深度学习的人脸表情识别系统
