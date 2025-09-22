import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
import torch.optim as optim
import json
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from saveModels import saveHelper
from sense_new import sense_v1
from torch.utils.data import DataLoader
from utils_deepen import npPSNR
from utils_deepen import plot_diagnostics
from utils_deepen import plot_ims
from utils_deepen import write
from utils_deepen import write_psnr
from data_builder import DataGenBrain

from energy_model import *
from network_unet import *
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
torch.cuda.empty_cache()
from datetime import datetime
import shutil
import argparse

#---------------------------------------------------------------------------------------------------
timestamp = datetime.now()
EXP_DIR = timestamp.strftime("%b%d_%H%M")+"/"

os.makedirs(EXP_DIR)
for folder in ['checkpoints', 'shortrun', 'stats', 'plots', 'code']:
    os.mkdir(EXP_DIR + folder)


# f = open("MuSE_init_DEEPEN.json")
# r=json.load(f)
# output_path = os.path.join(EXP_DIR, "MuSE_init_DEEPEN.json")



parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, required=True, help='Path to the JSON config file')
args = parser.parse_args()

# === Load the specified JSON config ===
with open(args.config, "r") as f:
    r = json.load(f)

# === Define output paths ===
config_filename = os.path.basename(args.config)
output_path = os.path.join(EXP_DIR, config_filename)



with open(output_path, "w") as f:
    json.dump(r, f, indent=4)
    
script_path = os.path.abspath(__file__)
destination_dir = os.path.join(EXP_DIR, "code", os.path.basename(script_path))
shutil.copy(script_path, destination_dir)
#---------------------------------------------------------------------------------------------------
device_name = r["device"]
device = torch.device(device_name)
acc= r["acc"]
mask_type= r["mask_type"] # False->Poisson sampling; True->1D sampling
rd=DataGenBrain(start_sub=r["start_sub"], num_sub=r["num_sub"],device=device, acc=acc, mask_type=mask_type,contrast=3)#45 
batch_size= r["batchSz"]
data_loader = DataLoader(dataset=rd, batch_size=batch_size, shuffle=True)
#---------------------------------------------------------------------------------------------------
net=UNetRes(in_nc=2, out_nc=2,nc=[64, 128, 256, 512])
net= net.to(device)
energy_net = EBM(net)

if r["load_model"]:
    fname = r["fname"]
    
    energy_net.load_state_dict(torch.load(fname))
    energy_net.train()
    print('Implicit energy model loaded!')
#---------------------------------------------------------------------------------------------------

if r["Langevin"] == 'Annealing':
    num_steps = 300
    sigma_min = .002
    sigma_max = 5
    rho = 7
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([(t_steps), torch.zeros_like(t_steps[:1])]) # t_N = 0
    inference_std = 0.34
    score_std =1
    L = 5
    max_iter =len(t_steps)
elif r["Langevin"] == 'Unrolled_Langevin':
    step_size = r["step_size"]
    max_iter = r["max_iter"]
    inference_std = 0.34
    score_std =1
    L = 5
        
        
    
#---------------------------------------------------------------------------------------------------
def Langevin_sampling_annealing(x_iter,energy_net,A,b,tstCsm,tstMask,mask_csm,inference_std,score_std,L,max_iter,t_steps):
    step_size = torch.tensor(1/((1/inference_std**2)+(L/score_std**2))).to(device)
    ratio= (inference_std**2)
    Atb = A.adjoint(b,tstCsm)
    r_s_t = torch.zeros(1).to(device)
    energy_net = energy_net.eval()
    for i in range(max_iter):
        t = t_steps[i]
        s= x_iter.clone()
        s = s.requires_grad_(True)
        cost,score = energy_net.giveScore(s)
        del s
        score = score.detach()
        cost = cost.detach()
        with torch.no_grad():
            grad = ((A.ATA(x_iter,tstCsm,tstMask) - Atb)/ratio) + ((score)/score_std**2)
            del cost, score
            grad_norm = torch.norm((grad).reshape(grad.shape[0], -1), dim=-1).mean()
        
            r_s_t = r_s_t +grad_norm
            #gradient descent
            x_iter_no_noise = x_iter - (step_size*grad) 
            mask_z = torch.randn_like(x_iter)*mask_csm
            x_iter = x_iter_no_noise + torch.sqrt(2*step_size*t)*mask_z
    energy_net = energy_net.train()
    return x_iter_no_noise,r_s_t

def Langevin_steps_unrolled(x_iter,energy_net,A,b,tstCsm,tstMask,mask_csm,inference_std,score_std,L,max_iter,step_size):
    step_size = torch.tensor(step_size).to(device)
    ratio= (inference_std**2)
    Atb = A.adjoint(b,tstCsm)
    r_s_t = torch.zeros(1).to(device)
    
    if not x_iter.requires_grad:
        x_iter.requires_grad_(True)
        
    for i in range(max_iter):
        cost,score = energy_net.giveScore(x_iter)
        del cost
        grad = ((A.ATA(x_iter,tstCsm,tstMask) - Atb)/ratio) + ((score)/score_std**2)
        grad_norm = torch.norm((grad).reshape(grad.shape[0], -1), dim=-1).mean()
        grad_norm = grad_norm.detach()
        r_s_t = r_s_t +grad_norm
        
        #gradient descent
        x_iter = x_iter - (step_size*grad) 
        
        if i == max_iter -1:
            x_iter = x_iter
        else:
            mask_z = torch.randn_like(x_iter).detach()*mask_csm
            x_iter = x_iter + torch.sqrt(2*step_size)*mask_z #no annealing
            x_iter.requires_grad_(True)
        
        
         
    del score 
    r_s_t = r_s_t.detach()
    return x_iter,r_s_t.squeeze()/max_iter
#--------------------------------------------------------------------------------------------------
data_noise_std =r["data_noise_std"]
rate = r["rate"] #1e-7
optimizer1 =Adam(energy_net.parameters(), lr=rate)
noise_add = r["noise_add"]
n_epochs = r["epochs"]





A = sense_v1(10)




t_loss1= []
t_loss1_ratio =[]
energy_true_loss=[]
energy_actual_img_loss = []
energy_fake_loss=[]
data_true_loss=[]
data_fake_loss=[]
avg_grad_epoch=[]
psnr_epoch = []
psnr_iter=[]

fname_Deepen =EXP_DIR+"checkpoints/"


schedule = r["schedule"]
if schedule:
    if r["schedule_type"] == "StepLR":
        scheduler =  optim.lr_scheduler.StepLR(optimizer1, r["update"], gamma= r["gamma"])
    elif r["schedule_type"] == "Plateau":
        scheduler =  ReduceLROnPlateau(optimizer1, 'min')
    else:
        print('unknown schedule')
        
    





tqdm_epoch = np.arange(0,n_epochs)
d_s_t_record = torch.zeros(n_epochs).to(device)  # energy difference between positive and negative samples
r_s_t_record = torch.zeros(n_epochs).to(device)  # average image gradient magnitude along Langevin path
#--------------------------------------------------------------------------
print("Training begins!")
#print("Schedular is trained off!")
#-------------------------------------------------------------------------
for epoch in tqdm_epoch:
   
        
        
    
    avg_loss1 = torch.zeros(1,dtype=torch.double)
    avg_loss_ratio=torch.zeros(1,dtype=torch.double)
    avg_energy_true_loss =  torch.zeros(1,dtype=torch.double)
    avg_data_true_loss =torch.zeros(1,dtype=torch.double)
    avg_energy_fake_loss=torch.zeros(1,dtype=torch.double)
    avg_data_fake_loss=torch.zeros(1,dtype=torch.double)
    avg_energy_actual_img_loss =torch.zeros(1,dtype=torch.double)
    avg_grad  = torch.zeros(1,dtype=torch.double)
    
    num_items = 0
    for tstOrg,b,tstCsm,tstMask,idx in data_loader:
        tstOrg = torch.squeeze(tstOrg,1)
        tstOrg =  tstOrg.type(torch.complex64)
        tstCsm = torch.squeeze(tstCsm,1)
        mask_csm_temp = torch.sum(torch.abs(tstCsm)**2,dim=1)
        
        mask_csm = torch.unsqueeze(mask_csm_temp,1)
        tstMask = torch.squeeze(tstMask,1)
        tstOrg  = tstOrg.to(device)
        b = torch.squeeze(b,1)
        
        if(tstOrg.shape[0]==batch_size):
            #posterior energy computation over true samples
            if noise_add:
                img_noised = tstOrg + data_noise_std*torch.randn_like(tstOrg) #noise added to make prior distribution smoother
            else:
                img_noised = tstOrg
            
           
            #fake data generation using sampling 
            if r["init"] == 'Random':
                x_init = torch.randn_like(tstOrg)
                x_init = x_init*mask_csm
            elif r["init"] == 'Sense':
                Atb = A.adjoint(b,tstCsm)
                x_tilde = A.sense_sol(Atb,Atb, 100, tstCsm, tstMask) 
                x_init = x_tilde
            elif r["init"] == 'Data_Point':
                x_init = tstOrg
                
            if r["Langevin"] == 'Annealing':   
                x_fake,r_s_t= Langevin_sampling_annealing(x_init,energy_net,A,b,tstCsm,tstMask,mask_csm,inference_std,score_std,L,max_iter,t_steps)
            elif r["Langevin"] == 'Unrolled_Langevin':
                x_fake,r_s_t= Langevin_steps_unrolled(x_init,energy_net,A,b,tstCsm,tstMask,mask_csm,inference_std,score_std,L,max_iter,step_size)
                
                
            
            
            cost1 = energy_net(img_noised) 
            cost2 = energy_net(x_fake)
           
        
            loss = cost1.mean()-cost2.mean()
            optimizer1.zero_grad()
            loss.backward()    
            optimizer1.step()
            
            del x_fake

                

                    
            with torch.no_grad():     

                avg_loss1 = avg_loss1 + loss.item() * tstOrg.shape[0]  
     
                avg_energy_true_loss =  avg_energy_true_loss + cost1.mean().item()*tstOrg.shape[0]
                avg_energy_fake_loss = avg_energy_fake_loss +   (cost2).mean().item()*tstOrg.shape[0]
                avg_grad = avg_grad + r_s_t.item()*tstOrg.shape[0]
                num_items = num_items+ tstOrg.shape[0] 
                    
        
    t_loss1.append((avg_loss1/num_items).item())
  
    avg_grad_epoch.append((avg_grad/num_items).item())
    energy_true_loss.append((avg_energy_true_loss/num_items).item())
    energy_fake_loss.append((avg_energy_fake_loss/num_items).item())
    
    if schedule =="StepLR":
        scheduler.step()
    elif schedule == "Plateau":
        scheduler.step(avg_loss1)
    
                        
  
        
        
    print("ep ",epoch," energynet:",avg_loss1.item()/num_items)  
    if schedule:
            print(epoch, optimizer1.param_groups[0]['lr'])
            #print(epoch,scheduler.get_last_lr())
    if(np.mod(epoch,5)==0):
        
            
         
        
        #evaluating PSNR
#         tstOrg_val,b_val,tstCsm_val,tstMask_val,idx_val =rd[0]
#         tstOrg_val=tstOrg_val.type(torch.complex64)
#         org_val= np.squeeze(torch.abs(tstOrg_val).detach().cpu().numpy())
#         mask_csm_temp_val= torch.sum(torch.abs(tstCsm_val)**2,dim=1)
#         mask_csm_val = torch.unsqueeze(mask_csm_temp_val,0)
#         psnr_list = []
#         for i in range(5):
#             x_init=torch.randn_like(tstOrg_val)
#             x_init=x_init*mask_csm_val
#             energy_net = energy_net.eval()
#             x_langevin,r_s_t=Langevin_sampling_without_guidance(x_init,energy_net,A,b_val,tstCsm_val,tstMask_val, mask_csm_val,inference_std,score_std,L,max_iter,t_steps)
#             recon = np.squeeze(torch.abs(x_langevin).detach().cpu().numpy())
#             psnr = peak_signal_noise_ratio(org_val, recon, data_range=org_val.max())
#             print(psnr)
#             psnr_list.append(psnr)
        
#         summary_psnr = EXP_DIR + "stats/summary_psnr.txt"
#         write_psnr(summary_psnr, psnr_list, epoch.item())
        
            
#         energy_net = energy_net.train()
        
        
        file_name = 'net'+str(epoch)+".pt"
        torch.save(energy_net.state_dict(),fname_Deepen+file_name)
        
        summary = EXP_DIR + "stats/summary.txt"
        write(summary,"tloss",avg_loss1.item()/num_items, epoch.item())
        if epoch>0:
            plot_diagnostics(epoch, torch.tensor(t_loss1), torch.tensor(avg_grad_epoch), EXP_DIR + 'plots/')


            



plt.plot((torch.tensor(t_loss1)))
plt.savefig(os.path.join(EXP_DIR, 'plots/loss.pdf'), format='pdf')

# plt.figure(figsize=(7,6))
# plt.subplot(131)
# plt.plot((torch.tensor(energy_true_loss)))
# plt.plot((torch.tensor(energy_fake_loss)))
# plt.title("Energy")
# plt.subplot(132)
# plt.plot(torch.tensor(data_true_loss))
# plt.plot(torch.tensor(data_fake_loss))
# plt.title("Data")
# plt.subplot(133)
# true_total = torch.tensor(energy_true_loss)+ (torch.tensor(data_true_loss))
# plt.plot((true_total))
# fake_total = torch.tensor(energy_fake_loss)+ (torch.tensor(data_fake_loss))
# plt.plot(fake_total)
# plt.title("Total Energy")




 








# psnr_imgs


# In[ ]:




