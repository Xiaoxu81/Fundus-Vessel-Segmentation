import cv2
import matplotlib.pyplot as plt

img = cv2.imread('./FundusVessels/Annotations/0.png', 0)

# 显示图像
plt.imshow(img, cmap=plt.cm.gray)
plt.show()

# 保存图像
plt.imshow(img, cmap=plt.cm.gray)
plt.savefig('00.jpg')
