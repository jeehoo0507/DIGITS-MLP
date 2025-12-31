import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt 
from sklearn.datasets import load_digits

digits = load_digits()

X = torch.FloatTensor(digits.data)     
Y = torch.LongTensor(digits.target)   

model = nn.Sequential(
    nn.Linear(64, 32), 
    nn.ReLU(),        
    nn.Linear(32, 16), 
    nn.ReLU(),       
    nn.Linear(16, 10)  
)

loss_fn = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters())

losses = []


for epoch in range(100+1):

  hypothesis = model(X)        
  cost = loss_fn(hypothesis, Y)  

  optimizer.zero_grad()    
  cost.backward()            
  optimizer.step()          

  if epoch % 10 == 0:
    print('Epoch {:4d}/{} Cost: {:.6f}'.format(
            epoch, 100, cost.item()
        ))

  losses.append(cost.item())

plt.plot(losses)
plt.show() 