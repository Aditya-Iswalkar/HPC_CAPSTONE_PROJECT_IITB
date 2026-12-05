from dataset import get_cifar10_loaders

train_loader, _validation_loader, test_loader = get_cifar10_loaders()

print("Training images:", len(train_loader.dataset))
print("Test images:", len(test_loader.dataset))

images, labels = next(iter(train_loader))

print("Batch image shape:", images.shape)
print("Batch label shape:", labels.shape)
print("Image data type:", images.dtype)
