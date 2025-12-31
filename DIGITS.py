import matplotlib.pyplot as plt 
from sklearn.datasets import load_digits
digits = load_digits() 

print(digits.images[0])
print(digits.target[0])
print(len(digits.images))  


images_and_labels = list(zip(digits.images, digits.target))
for index, (image, label) in enumerate(images_and_labels[:5]): # 5개 샘플
    plt.subplot(2, 5, index + 1)
    plt.axis('off')
    plt.imshow(image, cmap=plt.cm.gray_r, interpolation='nearest')
    plt.title('sample: %i' % label)
plt.show()


for i in range(5):
  print(i,'번 인덱스 샘플의 레이블 : ',digits.target[i])

print(digits.data[0])
