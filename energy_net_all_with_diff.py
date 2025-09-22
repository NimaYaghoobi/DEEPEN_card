"""
Created on Wed Jul 2 2025

@author: Nima
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
# ---------------- Activation ----------------
class act(nn.Module):
    def __init__(self,type="swish"):
        super().__init__()
        self.x = None
        self.type = type
       
                        
    def forward(self, x):
        # self.x = x.detach()
        self.x = x
        
        if(self.type=="swish"):
            return x * torch.sigmoid(x)
        elif(self.type=="quadratic"):
            return (x**2)/2
        elif(self.type=="relu"):
            return x*(x>0)
        elif(self.type=="sigmoid"):
            return torch.sigmoid(x)
        elif(self.type=="tanh"):
            return torch.tanh(x)
        elif(self.type=="abs"):
            return torch.abs(x)
        elif(self.type=="linear"):
            return x


        
    def d(self,y):
        if(self.type=="swish"):
            x = torch.sigmoid(self.x) + self.x*torch.sigmoid(self.x)*(1-torch.sigmoid(self.x))
        elif(self.type=="quadratic"):
            x=self.x
        elif(self.type=="sigmoid"):
            x = torch.sigmoid(self.x)*(1-torch.sigmoid(self.x))
        elif(self.type=="relu"):
            x = self.x>0
        elif(self.type=="tanh"):
            x = 1-torch.tanh(self.x)**2
        elif(self.type=="abs"):
            x = 2*(self.x >=0)-1
        elif(self.type=="linear"):
            return torch.ones_like(self.x)
  
        y = y*x
        self.x = None
        return y

# ------------- Convolution (no bias) -------------------
class Conv2DWithDiff(nn.Module):
    def __init__(self, in_c, out_c, k, stride=1, padding=0, T=False):
        super().__init__()
        self.T = T
        self.weight_shape = None
        if T:
            self.op = nn.ConvTranspose2d(in_c, out_c, k,
                                         stride=stride,
                                         padding=padding,
                                         bias=False)
        else:
            self.op = nn.Conv2d(in_c, out_c, k,
                                 stride=stride,
                                 padding=padding,
                                 bias=False)

    def forward(self, x):
        self.weight_shape = self.op.weight.shape

        return self.op(x)

    def d(self, y):

        if self.T:
            return F.conv2d(y,
                            self.op.weight,
                            stride=self.op.stride,
                            padding=self.op.padding)
        else:

            return F.conv_transpose2d(y,
                                      self.op.weight,
                                      stride=self.op.stride,
                                      padding=self.op.padding)
        
# ------------- Add Block -------------------
class Add(nn.Module):
    def __init__(self):
        super().__init__()
        self.x1 = None
        self.x2 = None

    def forward(self, x1, x2):
        # self.x1 = x1.detach()
        # self.x2 = x2.detach()
        self.x1 = x1
        self.x2 = x2
        return x1 + x2

    def d(self, grad_out):
        return grad_out, grad_out

 # ------------- Split Block -------------------   
class Split(nn.Module):
    def __init__(self):
        super().__init__()
        self.saved_input = None
        self.grad_from_skip = None
        self.grad_from_main = None

    def forward(self, x):
        # self.saved_input = x.detach()
        self.saved_input = x
        return x, x

    def d(self, grad):
        if self.grad_from_skip is None:
            self.grad_from_skip = grad
            return None
        else:
            self.grad_from_main = grad
            total_grad = self.grad_from_skip + self.grad_from_main
            self.grad_from_skip = None
            self.grad_from_main = None
            return total_grad    
    
# ------------- Adder -------------------
class adder(nn.Module):
    def __init__(self,x=None,y=None):
        self.x =x
        self.y = y
    def residual(self,x,y):
        # self.x = x.detach()
        # self.y = y.detach()
        self.x = x
        self.y = y
        self.z = x-y
        return self.z
    def d_y(self,x,y):
        return -self.z
    def d_x(self,x,y):
        return self.z
    
# ------------- DiffBlock: CRC -------------------
class DiffBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = Conv2DWithDiff(channels, channels,
                                     k=3, stride=1, padding=1)
        self.act1  = act("relu")
        self.conv2 = Conv2DWithDiff(channels, channels,
                                     k=3, stride=1, padding=1)
        self.x = None
        self.y1 = None
        self.y2 = None

    def forward(self, x):

        self.y1 = self.conv1(x)
        self.y1 = self.act1(self.y1)
        self.y2 = self.conv2(self.y1)
        return self.y2

    def d(self, y):

        g2 = self.conv2.d(y)
        g1 = self.act1.d(g2)
        g0 = self.conv1.d(g1)

        return g0
    
# ------------- DiffResBlock: CRC + internal skip -------------------
class DiffResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = Conv2DWithDiff(channels, channels,
                                     k=3, stride=1, padding=1)
        self.act1  = act("relu")
        self.conv2 = Conv2DWithDiff(channels, channels,
                                     k=3, stride=1, padding=1)
        self.x = None
        self.y1 = None
        self.y2 = None

    def forward(self, x):

        self.x = x
        self.y1 = self.conv1(x)
        self.y1 = self.act1(self.y1)
        self.y2 = self.conv2(self.y1)
        return x + self.y2

    def d(self, y):

        grad_skip = y
        g2 = self.conv2.d(y)
        g1 = self.act1.d(g2)
        g0 = self.conv1.d(g1)

        return grad_skip + g0  
    
# ------------- UNetWithDiff -------------------
class UNetWithDiff(nn.Module):
    def __init__(self,
                 in_nc=1,
                 out_nc=1,
                 nc=[64,128,256,512],
                 nb=4,
                 mod=1,
                 isComplex=True):
        super().__init__()
        self.saved_blocks = []
        self.mod = mod
        self.isComplex = isComplex
        
        self.add0 = Add()
        self.add1 = Add()
        self.add2 = Add()
        self.add3 = Add()
        
        self.split0 = Split()
        self.split1 = Split()
        self.split2 = Split()
        self.split3 = Split()

        if isComplex:
            in_nc *= 2
            out_nc *= 2

        self.m_head = Conv2DWithDiff(in_nc, nc[0], k=3,
                                      stride=1, padding=1)

        self.m_down1 = self._down_block(nc[0], nc[1], nb)
        self.m_down2 = self._down_block(nc[1], nc[2], nb)
        self.m_down3 = self._down_block(nc[2], nc[3], nb)

        self.m_body  = nn.ModuleList(
            [DiffBlock(nc[3]) for _ in range(nb)]
        )

        self.m_up3   = self._up_block(nc[3], nc[2], nb)
        self.m_up2   = self._up_block(nc[2], nc[1], nb)
        self.m_up1   = self._up_block(nc[1], nc[0], nb)

        self.m_tail   = Conv2DWithDiff(nc[0], out_nc,
                                       k=3, stride=1, padding=1)

    def _down_block(self, in_c, out_c, nb):
        blocks = nn.ModuleList([
            *[DiffBlock(in_c) for _ in range(nb)],
            Conv2DWithDiff(in_c, out_c, k=2,
                           stride=2, padding=0)
        ])
        return blocks

    def _up_block(self, in_c, out_c, nb):
        blocks = nn.ModuleList([
            Conv2DWithDiff(in_c, out_c, k=2,
                           stride=2, padding=0, T=True),
            *[DiffBlock(out_c) for _ in range(nb)]
        ])
        return blocks

    def forward_network(self, x0):
        self.saved_blocks.clear()

        def fwd(blocks, x):
            for b in blocks:
                self.saved_blocks.append(b)

                if isinstance(x, list):
                    x = b(*x)
                else:
                    x = b(x)

                    
            return x

        
        x1 = fwd([self.m_head],             x0)
        x1, x1_skip = fwd([self.split0],    x1)
        
        x2 = fwd(self.m_down1,              x1)
        x2, x2_skip = fwd([self.split1],    x2)

        x3 = fwd(self.m_down2,              x2)
        x3, x3_skip = fwd([self.split2],    x3)

        x4 = fwd(self.m_down3,              x3)
        x4, x4_skip = fwd([self.split3],    x4)

        x5 = fwd(self.m_body,               x4)
        
        x6 = fwd([self.add3],     [x4_skip,x5])
        x7 = fwd(self.m_up3,                x6)
        
        x8 = fwd([self.add2],     [x3_skip,x7])
        x9 = fwd(self.m_up2,                x8)

        x10 = fwd([self.add1],    [x2_skip,x9])
        x11 = fwd(self.m_up1,              x10)

        x12 = fwd([self.add0],   [x1_skip,x11])
        x13 = fwd([self.m_tail],           x12)



        return x13

    
    
    def backward_chain_rule(self, grad):
        split_map = {
            self.add0: self.split0,
            self.add1: self.split1,
            self.add2: self.split2,
            self.add3: self.split3
        }

        for i, block in reversed(list(enumerate(self.saved_blocks))):
            # #############################################
            # block_name = type(block).__name__
            # #############################################

            if isinstance(block, Add):
                g_skip, grad_main = block.d(grad)

                split_block = split_map[block]
                g_None = split_block.d(g_skip) 
                
                # #############################################
                # print(f"Backward Block {i}: {block_name}, Weight shape: N/A, Grad shape: {grad.shape}")
                # #############################################

                grad = grad_main 

            else:
                
#                 #############################################
#                 if hasattr(block, 'op') and hasattr(block.op, 'weight'):
#                     weight_shape = tuple(block.op.weight.shape)
#                 elif hasattr(block, 'weight_shape') and block.weight_shape is not None:
#                     weight_shape = block.weight_shape
#                 else:
#                     weight_shape = "N/A"

#                 print(f"Backward Block {i}: {block_name}, Weight shape: {weight_shape}, Grad shape: {grad.shape}")
#                 #############################################
                
                grad = block.d(grad)

        return grad  


    def forward_and_score(self, x_input):
        # x_input = x_input.detach()
        # x_input.requires_grad = False
        x = torch.cat([x_input.real, x_input.imag], dim=1) if self.isComplex else x_input

        psi_x = self.forward_network(x)
#         ############################################
#         print("\n--- Saved Blocks and Weights ---")
#         for i, block in enumerate(self.saved_blocks):
#             block_type = block.__class__.__name__

#             if isinstance(block, Conv2DWithDiff):
#                 weight_shape = tuple(block.op.weight.shape)
#             else:
#                 weight_shape = "N/A"

#             print(f"Block {i}: {block_type}, Weight shape: {weight_shape}")
#         print("*********************************")
#         #######################################################
        z = adder()
        res = z.residual(psi_x, x)

        if self.mod == 0:
            energy = psi_x.view(psi_x.shape[0], -1).sum(dim=1, keepdim=True)
            score = self.backward_chain_rule(torch.ones_like(psi_x))

        elif self.mod == 1:
            energy = 0.5 * torch.unsqueeze(torch.sum(res.abs() ** 2, dim=(1, 2, 3), keepdim=True),-1)
            E_x1 = -res
            E_y1 = res
            score = E_x1 + self.backward_chain_rule(E_y1)

        else:
            energy = 0.5 * torch.sum(x ** 2, dim=(1, 2, 3), keepdim=True) - psi_x.view(psi_x.shape[0], -1).sum(dim=1, keepdim=True)
            score = x - self.backward_chain_rule(torch.ones_like(psi_x))

        if self.isComplex:
            n = score.shape[1] // 2
            score = torch.complex(score[:, :n], score[:, n:])

        return energy, score
    

# ------------- UNetResWithDiff -------------------
class UNetResWithDiff(nn.Module):
    def __init__(self,
                 in_nc=1,
                 out_nc=1,
                 nc=[64,128,256,512],
                 nb=4,
                 mod=1,
                 isComplex=True):
        super().__init__()
        self.saved_blocks = []
        self.mod = mod
        self.isComplex = isComplex
        
        self.add0 = Add()
        self.add1 = Add()
        self.add2 = Add()
        self.add3 = Add()
        
        self.split0 = Split()
        self.split1 = Split()
        self.split2 = Split()
        self.split3 = Split()

        if isComplex:
            in_nc *= 2
            out_nc *= 2

        self.m_head = Conv2DWithDiff(in_nc, nc[0], k=3,
                                      stride=1, padding=1)

        self.m_down1 = self._down_block(nc[0], nc[1], nb)
        self.m_down2 = self._down_block(nc[1], nc[2], nb)
        self.m_down3 = self._down_block(nc[2], nc[3], nb)

        self.m_body  = nn.ModuleList(
            [DiffBlock(nc[3]) for _ in range(nb)]
        )

        self.m_up3   = self._up_block(nc[3], nc[2], nb)
        self.m_up2   = self._up_block(nc[2], nc[1], nb)
        self.m_up1   = self._up_block(nc[1], nc[0], nb)

        self.m_tail   = Conv2DWithDiff(nc[0], out_nc,
                                       k=3, stride=1, padding=1)

    def _down_block(self, in_c, out_c, nb):
        blocks = nn.ModuleList([
            *[DiffResBlock(in_c) for _ in range(nb)],
            Conv2DWithDiff(in_c, out_c, k=2,
                           stride=2, padding=0)
        ])
        return blocks

    def _up_block(self, in_c, out_c, nb):
        blocks = nn.ModuleList([
            Conv2DWithDiff(in_c, out_c, k=2,
                           stride=2, padding=0, T=True),
            *[DiffResBlock(out_c) for _ in range(nb)]
        ])
        return blocks
    
    def _compute_pad_to_multiple(self,h, w, div=8):
        # pad bottom/right so that (H',W') are multiples of div
        Ht = int(math.ceil(h / div) * div)
        Wt = int(math.ceil(w / div) * div)
        pad_b = Ht - h
        pad_r = Wt - w
        # F.pad expects (left, right, top, bottom)
        return (0, pad_r, 0, pad_b), Ht, Wt

    def _crop_to_hw(self,x, h, w):
        return x[..., :h, :w]

    def forward_network(self, x0):
        self.saved_blocks.clear()

        def fwd(blocks, x):
            for b in blocks:
                self.saved_blocks.append(b)

                if isinstance(x, list):
                    x = b(*x)
                else:
                    x = b(x)
                    
            return x

        
        x1 = fwd([self.m_head],             x0)
        x1, x1_skip = fwd([self.split0],    x1)
        
        x2 = fwd(self.m_down1,              x1)
        x2, x2_skip = fwd([self.split1],    x2)

        x3 = fwd(self.m_down2,              x2)
        x3, x3_skip = fwd([self.split2],    x3)

        x4 = fwd(self.m_down3,              x3)
        x4, x4_skip = fwd([self.split3],    x4)

        x5 = fwd(self.m_body,               x4)
        
        x6 = fwd([self.add3],     [x4_skip,x5])
        x7 = fwd(self.m_up3,                x6)
        
        x8 = fwd([self.add2],     [x3_skip,x7])
        x9 = fwd(self.m_up2,                x8)

        x10 = fwd([self.add1],    [x2_skip,x9])
        x11 = fwd(self.m_up1,              x10)

        x12 = fwd([self.add0],   [x1_skip,x11])
        x13 = fwd([self.m_tail],           x12)



        return x13

    
    
    def backward_chain_rule(self, grad):
        split_map = {
            self.add0: self.split0,
            self.add1: self.split1,
            self.add2: self.split2,
            self.add3: self.split3
        }

        for i, block in reversed(list(enumerate(self.saved_blocks))):
            # #############################################
            # block_name = type(block).__name__
            # #############################################
            if isinstance(block, Add):
                g_skip, grad_main = block.d(grad)

                split_block = split_map[block]
                g_None = split_block.d(g_skip) 
                
                # #############################################
                # print(f"Backward Block {i}: {block_name}, Weight shape: N/A, Grad shape: {grad.shape}")
                # #############################################

                grad = grad_main 

            else:
                
#                 #############################################
#                 if hasattr(block, 'op') and hasattr(block.op, 'weight'):
#                     weight_shape = tuple(block.op.weight.shape)
#                 elif hasattr(block, 'weight_shape') and block.weight_shape is not None:
#                     weight_shape = block.weight_shape
#                 else:
#                     weight_shape = "N/A"

#                 print(f"Backward Block {i}: {block_name}, Weight shape: {weight_shape}, Grad shape: {grad.shape}")
#                 #############################################
                
                grad = block.d(grad)

        return grad  


    def forward_and_score(self, x_input):
        
        B, C_in, H, W = x_input.shape

        x = torch.cat([x_input.real, x_input.imag], dim=1) if self.isComplex else x_input
        
        pad, Hp, Wp = self._compute_pad_to_multiple(H, W, div=8)
        if pad != (0,0,0,0):

            x = F.pad(x, pad, mode='replicate')
        else:
            x = x

        psi_x = self.forward_network(x)

        z = adder()
        res = z.residual(psi_x, x)

        if self.mod == 0:
            energy = psi_x.view(psi_x.shape[0], -1).sum(dim=1, keepdim=True)
            score = self.backward_chain_rule(torch.ones_like(psi_x))

        elif self.mod == 1:
            energy = 0.5 * torch.unsqueeze(torch.sum(res.abs() ** 2, dim=(1, 2, 3), keepdim=True),-1)
            E_x1 = -res
            E_y1 = res
            score = E_x1 + self.backward_chain_rule(E_y1)

        else:
            energy = 0.5 * torch.sum(x ** 2, dim=(1, 2, 3), keepdim=True) - psi_x.view(psi_x.shape[0], -1).sum(dim=1, keepdim=True)
            score = x - self.backward_chain_rule(torch.ones_like(psi_x))
            
        if Hp != H or Wp != W:
            score = self._crop_to_hw(score, H, W)

        else:
            score = score

        if self.isComplex:
            n = score.shape[1] // 2
            score = torch.complex(score[:, :n], score[:, n:])

        return energy, score

