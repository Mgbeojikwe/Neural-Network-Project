import torch
import torch.nn as nn
from torch.autograd import grad
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from torch.optim.lr_scheduler import CyclicLR,StepLR,ReduceLROnPlateau
from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler
import os
import copy
import optuna
from optuna.trial import TrialState

import joblib






device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Activation_function(nn.Module):

  @staticmethod
  def forward(input):

    #return torch.sin(input)

     #return torch.cos(input)
     #  return torch.tan(input) leads to gradient explosion
     return torch.relu(input)       #most prefered based on comparison of results from f(t) functions

    #elu_AF = nn.ELU(alpha=1.0, inplace=False); return elu_AF(input)





class END_neural_net (nn.Module):



  def __init__(self, num_features, num_neurones):

     # super().__init__()
      super(END_neural_net, self).__init__()

      self.num_features = num_features
      self.num_targets= 2



      self.L1 = nn.Linear(num_features, num_neurones ) #; torch.nn.init.uniform_(self.L1.weight, -0.3, 0.3)
      self.L2 = nn.Linear(num_neurones, num_neurones ) #; torch.nn.init.uniform_(self.L1.weight, -0.3, 0.3)
      self.L3 = nn.Linear(num_neurones, num_neurones)
      self.L4 = nn.Linear(num_neurones, num_neurones)
      self.L5 = nn.Linear(num_neurones, num_neurones)
      self.L6 = nn.Linear(num_neurones, num_neurones)



      self.output_L = nn.Linear(num_neurones, self.num_targets ) #; torch.nn.init.uniform_(self.L1.weight, -0.3, 0.3)

      #self.dropout = nn.Dropout(0.2)

      self.actnf = Activation_function()                              #making the "Activation_function" an instance attribute in "END_neural_net" class


  def forward(self, input):



      features_m = input[:,:self.num_features]


      #time =torch.tensor( features_m[:,0], dtype=torch.float32, requires_grad=True ) # Set requires_grad=True for the time tensor
      time = input[:,0].clone().detach().requires_grad_(True)


      dQdT_actual= []
      dPdT_actual = []

      #exception handling to ensure code does not crashes if only features are passed


      try:

        q_p_matrix = input[:,2:4]
        dQdT_actual = input[:,4]
        dPdT_actual = input[:,5]


      except Exception as e:

            dQdT_actual = torch.zeros(1)
            dPdT_actual= dQdT_actual
            q_p_matrix = dQdT_actual

      #obtaining the actual velocities (momentum and position rates)


      h1 = self.L1(features_m); out1= self.actnf(h1)

      #out1_drop = self.dropout(out1)

      h2 = self.L2(out1) ;  out2 = self.actnf(h2)
      h3 = self.L3(out2);  out3 = self.actnf(h3)
      h4 = self.L4(out3);  out4 = self.actnf(h4)
      h5 = self.L5(out4);  out5 = self.actnf(h5)
      h6 = self.L6(out5) ;  out6 = self.actnf(h6)

      r = self.output_L(out6)

      N1_pred = r[:,0].reshape(-1,1)
      N2_pred = r[:,1].reshape(-1,1)


      return (N1_pred, N2_pred,time,dQdT_actual,dPdT_actual,q_p_matrix)


def dydx(y,x):



  return grad([y],[x], grad_outputs=torch.ones(x.shape, dtype=torch.float32), create_graph=True)[0]



# def Hamiltonian_loss(N1_pred, N2_pred, t, dQdT_actual, dPdT_actual, val_set = False):
def Hamiltonian_loss(N1_pred, N2_pred, t, dQdT_actual, dPdT_actual):

    t =t.reshape(-1,1)
    t = t.to("cpu")

    f = t

    #f=  torch.cos(t )
    #f = torch.sin(t )
    #f = -torch.sin(t)
    #f = 1 - torch.sin(t)     #showed more accuracy than others in predicting training data
    #f= torch.exp(-t)
    #f= torch.tan(t )
    #f = 1 - torch.tan(t)
    #f= 1 - torch.exp(-t )

    """
    move the objects produced from using "model" to CPU because "autograd.grad" prefers
    to work in the CPU

    """

    N1_pred = N1_pred.to("cpu")
    N2_pred = N2_pred.to("cpu")

    dQdT_actual = dQdT_actual.to("cpu")
    dPdT_actual = dPdT_actual.to("cpu")


    q = f*N1_pred

    p = f*N2_pred



    dqdt_pred = dydx(q,t)
    dpdt_pred = dydx(p,t)






    """
    Mean Square Error (MSE) is prefered when builing a model that considers outliers, thus improving the generalization of the model
    """

    diff_p = (dpdt_pred - dPdT_actual)**2      # diff in momentum rate
    loss_p = diff_p.mean()

    diff_q= ( dqdt_pred - dQdT_actual)**2
    loss_q = diff_q.mean()

    total_loss = loss_p + loss_q


    """
      Mean Absolute Error (MAE) is prefered when buliding a model that does not consider outliers
    """

    # diff_p= dpdt_pred - dPdT_actual
    # diff_p = torch.abs(diff_p)
    # loss_p = diff_p.mean()

    # diff_q = dqdt_pred - dQdT_actual
    # diff_q = torch.abs( diff_q )
    # loss_q = diff_q.mean()
    # total_loss = loss_p + loss_q

    """
      RMSE
    """
    # diff_p= (dpdt_pred - dPdT_actual)**2
    # diff_q = (dqdt_pred - dQdT_actual)**2

    # loss_p = torch.sqrt (diff_p.mean())
    # loss_q = torch.sqrt (diff_q.mean())

    # total_loss = loss_p + loss_q


    f = f.to(device)

    return (total_loss, f )





def obtain_rates(dataset:torch.tensor) -> torch.tensor :
    """
      This function converts dataset from "t q_o elec_q elec_p C_1 dEdq dEdp"
      to "t q_o elec_q elec_p dqdt_actual dpdt_actual"
    """

    (num_rows, num_cols) = dataset.shape

    if (num_cols > 2 ):  #if working on training/validation/testing set

      data = torch.zeros([num_rows,6], dtype =  torch.float32)

      data[:,:4] = dataset[:,:4]

      Re_C_1 = dataset[:, 4]
      dEdq = dataset[:,5]
      dEdp = dataset[:,6]

      dqdt_actual = 2*(Re_C_1 * dEdp)
      dpdt_actual = -2*(Re_C_1 * dEdq)

      data[:,4] = dqdt_actual
      data[:,5] = dpdt_actual


      time_i = copy.deepcopy(data[:,0] )

      mask = time_i == 0

      time_i[mask] = 1

      q0 = copy.deepcopy(data[ : , 1  ] )
      data[ :,1 ] = q0/time_i

    else:   #if used in predicting the labels for two features dataset

      data = torch.zeros([num_rows,2], dtype=torch.float32)
      data = dataset[:,:]


      time_i = copy.deepcopy(data[:,0] )

      mask = time_i == 0

      time_i[mask] = 1

      q0 = copy.deepcopy(data[ : , 1  ] )
      data[ :,1 ] = q0/time_i


    return data


def load_data(file_path) -> torch.tensor:


     """
       This fucntion loads the dataset, and returns a tensor object
     """

     df=pd.DataFrame()

     if file_path.endswith("csv") :

        df = pd.read_csv(file_path)

     elif file_path.endswith("xlsx"):

        df = pd.read_excel(file_path)

     dataset = df.iloc[:,:].values

     dataset = torch.tensor(dataset, dtype=torch.float32, requires_grad=False) # Set requires_grad=False when loading the data

     #dataset = torch.tensor(dataset, dtype=torch.float32, requires_grad= True) # Set requires_grad=False when loading the data

     dataset = obtain_rates(dataset)   #generate the velocities

     return dataset


def plot(val_losses, train_losses,epochs, regulatn_term):

    plt.plot(epochs,train_losses,label="training_set")
    plt.plot(epochs, val_losses, label = "validation_set")
    plt.legend()
    plt.title("loss convergence when "+ r"$\lambda = $"+ str(regulatn_term) )
    plt.xlabel("epochs")
    plt.ylabel("loss")
    plt.savefig("loss_convergence.png", format="png")
    plt.show()
    plt.close()




file_path="...."
valset_file_path = "....."
num_features = 2


dataset = load_data(file_path)

val_data = load_data(valset_file_path)


dataset = dataset.data.numpy()

val_data= val_data.data.numpy()


""".......Standardizing using Normalization....."""


from sklearn.preprocessing import MinMaxScaler

obj_MinMax= MinMaxScaler()

dataset = obj_MinMax.fit_transform(dataset)


val_data = obj_MinMax.transform(val_data)



train_data = torch.tensor(dataset, dtype= torch.float32)
val_data = torch.tensor(val_data, dtype= torch.float32)




def  objective (trial):
                
                global val_data
                global train_data 


                SEED = 0

                BATCH_SIZE = 4
                NUM_NUE_min = 50
                NUM_NUE_max = 100
                Lr_min = 1e-7
                Lr_max = 1e-3
                LAMBDA = 0.1
                num_features = 2


                np.random.seed( SEED  )
                torch.manual_seed(SEED)


                NUM_NUERONES =  trial.suggest_int("num_neurones", NUM_NUE_min, NUM_NUE_max )
                LEARNING_RATE = trial.suggest_float("lr", Lr_min  , Lr_max,log=True)

                model = END_neural_net(num_features = num_features , num_neurones = NUM_NUERONES)




                Betas=[0.99, 0.999]
                optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas= Betas)




                model.to(device)

                max_epoch = 100  #10000

                (start,stop) = (0, max_epoch)


                loader_T = DataLoader( train_data, batch_size = BATCH_SIZE , shuffle= True )
                loader_V = DataLoader( val_data , batch_size =  BATCH_SIZE , shuffle= False )

                avg_loss = 0
                model.train()


                """ prevent suggestion of already considered trajectories  """

                states_to_consider = (TrialState.COMPLETE,)
                trials_to_consider = trial.study.get_trials(deepcopy=False, states=states_to_consider)

                #check if trajectory has already been evaluated

                for t in reversed(trials_to_consider):
                    if trial.params == t.params:
                        return t.params



                for epoch in range(start, stop) :

                      current_epoch_loss_sum = 0.0
                      num_batchs = 0

                      for ( data_T, data_V) in zip( loader_T , loader_V):

                            optimizer.zero_grad()

                            data_T = data_T.to(device)
                            data_V = data_V.to(device)

                            (N1_pred_T, N2_pred_T , time_T , dQdT_actual_T, dPdT_actual_T, q_p_matrix_T )  = model(data_T)

                            (loss_T,f_T ) = Hamiltonian_loss(N1_pred_T ,N2_pred_T, time_T , dQdT_actual_T, dPdT_actual_T)

                            # Combine losses for the current batch for backward pass
                            loss = loss_T 

                            loss.backward()

                            optimizer.step()

                            # Accumulate scalar loss for epoch monitoring
                            current_epoch_loss_sum += loss.item()
                            num_batchs += 1

                      # Update avg_loss with the average combined loss of the last epoch

                      avg_loss = current_epoch_loss_sum / num_batchs
                
                with torch.no_grad() :
                     
                     (N1_pred_V, N2_pred_V , time_V , dQdV_actual_V, dPdV_actual_V, q_p_matrix_V )  = model(data_V)

                     (loss_V,f_V ) = Hamiltonian_loss(N1_pred_V ,N2_pred_V, time_V , dQdV_actual_V, dPdV_actual_V)


                        
                return avg_loss
