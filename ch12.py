import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256), # layer 1
            nn.ReLU(),
            nn.Linear(256, 512), # layer 2
            nn.ReLU(),
            nn.Linear(512, 784),  # layer 3, 28x28 = 784 pixels
            nn.Tanh()  # output between -1 and 1, final activation
        )

    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 512),  # input layer
            nn.LeakyReLU(0.2),  # allows small negative gradients
            nn.Linear(512, 256),  # hidden layer
            nn.LeakyReLU(0.2),  # another leaky activation
            nn.Linear(256, 1),  # output layer
            nn.Sigmoid()  # squashes output to [0,1]
        )

    def forward(self, x):
        return self.model(x.view(-1, 784))  # flatten image

import torch.optim as optim

# initialize both networks - generator and discriminator
G = Generator(latent_dim=100)
D = Discriminator()

# separate optimizers for each network to update independently during training
optimizer_G = optim.Adam(G.parameters(), lr=0.0002)
optimizer_D = optim.Adam(D.parameters(), lr=0.0002)

# binary cross-entropy loss for classification
criterion = nn.BCELoss()

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(), # convert images to tensors
    transforms.Normalize((0.5,), (0.5,))  # scale to [-1, 1] to match tanh activation
])

mnist = datasets.MNIST('./data', train=True, download=True,
                       transform=transform)
dataloader = DataLoader(mnist, batch_size=64, shuffle=True)

num_epochs = 50 # network will see each training image 50 times in random batches

for epoch in range(num_epochs):
    for batch_idx, (real_images, _) in enumerate(dataloader):
        # real_images has shape of [batch_size, channels, height, width]
        # we ignore (_) digit labels since GANs do not need them
        batch_size = real_images.size(0)

        # create labels for real (1) and fake (0) data
        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)

        # reset discriminator gradients so previous ones do not add up
        optimizer_D.zero_grad()

        # train on real images: D(x) should output 1
        real_outputs = D(real_images)
        loss_real = criterion(real_outputs, real_labels)

        # generate fake images
        z = torch.randn(batch_size, 100)
        fake_images = G(z)

        # train on fake images: D(G(z)) should output 0
        fake_outputs = D(fake_images.detach())  # detach() stops gradients to G
        loss_fake = criterion(fake_outputs, fake_labels)

        # combined discriminator loss
        loss_D = loss_real + loss_fake
        loss_D.backward()
        optimizer_D.step()

        # reset generator gradients
        optimizer_G.zero_grad()

        # generate new fake images
        z = torch.randn(batch_size, 100)
        fake_images = G(z)

        # try to fool discriminator: want D(G(z)) = 1
        fake_outputs = D(fake_images)
        loss_G = criterion(fake_outputs, real_labels)  # using real_labels!

        loss_G.backward()
        optimizer_G.step()

        if epoch % 10 == 0 and batch_idx == 0:
            print(f"Epoch {epoch}: Loss_D = {loss_D.item():.4f}, Loss_G = {loss_G.item():.4f}")

            # at equilibrium, D should output ~0.5 for everything
            with torch.no_grad():
                real_score = D(real_images).mean()
                fake_score = D(fake_images).mean()
                print(f'  D(real) = {real_score:.3f}, D(fake) = {fake_score:.3f}')

def generate_samples(generator, num_samples=16):
    with torch.no_grad():
        z = torch.randn(num_samples, 100)
        fake_images = generator(z)
        # reshape flat vector back to 28x28 images
        fake_images = fake_images.view(num_samples, 1, 28, 28)
    return fake_images

# generate some random digits
new_digits = generate_samples(G)

import datetime
import os
from torchvision import transforms

def save_generated_samples(samples, output_dir='./generated'):
    ts = datetime.datetime.now() \
                 .isoformat() \
                 .translate(str.maketrans('T:', '_-'))
    path = os.path.join(output_dir, ts)
    os.makedirs(path, exist_ok=True)

    to_img = transforms.ToPILImage()
    for ix, sample in enumerate(samples):
        sample = (sample + 1) / 2  # rescale from [-1,1] to [0,1]
        img = to_img(sample)
        filepath = os.path.join(path, f'{ix}.jpg')
        img.save(filepath)

save_generated_samples(new_digits)
