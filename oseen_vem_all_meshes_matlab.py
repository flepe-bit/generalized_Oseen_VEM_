#!/usr/bin/env python3
"""Mixed H(div) VEM Oseen benchmark, degrees 1--3. Errors use polynomial reconstructions.
Dependencies: numpy, scipy, matplotlib. Domain [-1,1]^2. Alpha fixed to 1.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi
from scipy.io import savemat
from numpy.polynomial.legendre import leggauss,legvander
from collections import Counter

J=np.eye(4)-.5*np.outer([1,0,0,1],[1,0,0,1])

def exact(x,y):
    a,b=1-x*x,1-y*y
    u=np.array([-4*y*b*a*a,4*x*a*b*b])
    grad=np.array([[16*x*y*b*a,-4*a*a*(1-3*y*y)],[4*b*b*(1-3*x*x),-16*x*y*a*b]])
    lap=np.array([16*y*b*(1-3*x*x)+24*y*a*a,-24*x*b*b-16*x*a*(1-3*y*y)])
    return u,x,grad-np.outer(u,[1.,0.])-x*np.eye(2),-lap+grad[:,0]+u+np.array([1.,0.])

def clip(poly,n,b):
    out=[]
    for x,y in zip(poly,np.roll(poly,-1,axis=0)):
        a,c=x@n-b,y@n-b
        if a<=1e-12: out.append(x)
        if (a<=1e-12)!=(c<=1e-12): out.append(x+a/(a-c)*(y-x))
    return np.array(out)

def nonconvex_mesh(n):
    # Shared zigzag interfaces; boundary remains the square [-1,1]^2.
    h=2/n
    v=[(x,y) for y in np.linspace(-1,1,n+1) for x in np.linspace(-1,1,n+1)]
    edges={}
    def path(a,b):
        key=tuple(sorted((a,b)))
        if key not in edges:
            x,y=np.array(v[key[0]]),np.array(v[key[1]])
            d=y-x; normal=np.array([-d[1],d[0]])
            boundary=any(abs(x[j]-y[j])<1e-12 and abs(abs(x[j])-1)<1e-12 for j in range(2))
            ids=[]
            if not boundary:
                for t,shift in [(1/3,.16),(2/3,-.16)]:
                    ids.append(len(v)); v.append(tuple(x+t*d+shift*normal))
            edges[key]=ids
        ids=edges[key]
        return [a]+(ids if a==key[0] else ids[::-1])
    cells=[]
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i; b=a+1; c=b+n+1; d=a+n+1
            corners=[a,b,c,d]
            cells.append([idx for x,y in zip(corners,corners[1:]+corners[:1]) for idx in path(x,y)])
    return np.array(v),cells


def mesh(n,kind,seed):
    if kind=='nonconvex': return nonconvex_mesh(n)
    if kind in ('square','triangle'):
        v=np.array([(x,y) for y in np.linspace(-1,1,n+1) for x in np.linspace(-1,1,n+1)])
        cells=[]
        for j in range(n):
            for i in range(n):
                a=j*(n+1)+i; b=a+1; c=b+n+1; d=a+n+1
                cells.extend([[a,b,c],[a,c,d]] if kind=='triangle' else [[a,b,c,d]])
        return v,cells
    h=2/n
    if kind=='voronoi':
        centers=np.array([(-1+(i+.5)*h,-1+(j+.5)*h) for j in range(n) for i in range(n)])
        centers+=np.random.default_rng(seed).uniform(-.22*h,.22*h,centers.shape)
    else:
        centers=np.array([(-1+(i+.5*(j%2))*h,-1+j*h*np.sqrt(3)/2) for j in range(-2, int(2*n/np.sqrt(3))+4) for i in range(-2,n+3)])
    neighbors=[set() for _ in centers]
    for a,b in Voronoi(centers).ridge_points: neighbors[a].add(b); neighbors[b].add(a)
    v=[]; lookup={}; cells=[]
    for i,x in enumerate(centers):
        p=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
        for j in sorted(neighbors[i]):
            y=centers[j]; p=clip(p,y-x,(y@y-x@x)/2)
            if len(p)<3: break
        if len(p)<3: continue
        ids=[]
        for pt in p:
            key=tuple(np.round(pt,10))
            if key not in lookup: lookup[key]=len(v); v.append(key)
            idx=lookup[key]
            if not ids or idx!=ids[-1]: ids.append(idx)
        if ids and ids[0]==ids[-1]: ids.pop()
        if len(set(ids))>=3:
            q=np.array([v[a] for a in ids]); area=np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1))/2
            if area>1e-12: cells.append(ids)
    return np.array(v),cells

def powers(k): return [(i,d-i) for d in range(k+1) for i in range(d,-1,-1)]
def poly(x,p): return np.array([x[:,0]**i*x[:,1]**j for i,j in p]).T

def geom(v):
    w=np.roll(v,-1,axis=0); z=v[:,0]*w[:,1]-v[:,1]*w[:,0]; A=z.sum()/2
    c=((v+w)*z[:,None]).sum(0)/(6*A); h=np.linalg.norm(v[:,None]-v[None,:],axis=2).max()
    return A,c,h

def cross(a,b):
    return a[0]*b[1]-a[1]*b[0]


def triangles(v,c):
    tol=1e-12*np.max(np.linalg.norm(v[:,None]-v[None,:],axis=2))**2
    if all(cross(b-a,d-b)>=-tol for a,b,d in zip(v,np.roll(v,-1,axis=0),np.roll(v,-2,axis=0))):
        return [(c,a,b) for a,b in zip(v,np.roll(v,-1,axis=0))]
    ids=list(range(len(v))); out=[]
    while len(ids)>3:
        for j,b in enumerate(ids):
            a=ids[j-1]; d=ids[(j+1)%len(ids)]; A,B,C=v[[a,b,d]]
            if cross(B-A,C-A)<=tol: continue
            if any(min(cross(B-A,v[i]-A),cross(C-B,v[i]-B),cross(A-C,v[i]-C))>=-tol for i in ids if i not in (a,b,d)): continue
            out.append((A,B,C)); ids.pop(j); break
        else: raise RuntimeError('Polygon triangulation failed')
    out.append(tuple(v[ids])); return out


def quad(v,c,n):
    z,w=leggauss(n); z=(z+1)/2; w=w/2
    r,t=np.meshgrid(z,z,indexing='ij'); r=r.ravel(); t=t.ravel(); wt=np.outer(w,w).ravel()*(1-r)
    xs=[]; ws=[]
    for origin,a,b in triangles(v,c):
        xs.append(origin+r[:,None]*(a-origin)+((1-r)*t)[:,None]*(b-origin)); ws.append(wt*abs(np.linalg.det(np.stack([a-origin,b-origin]))))
    return np.concatenate(xs),np.concatenate(ws)

def local(v,k):
    A,c,h=geom(v); p=powers(k); pp=powers(k+1); m=len(p); ng=m-1; nc=k*(k+1)//2; e=len(v); nd=e*(k+1)+ng+nc
    x,w=quad(v,c,max(6,k+2)); X=(x-c)/h; q=poly(X,p); Q=poly(X,pp); M=q.T@(w[:,None]*q)
    V=np.zeros((len(x),2,2*m)); V[:,0,:m]=q; V[:,1,m:]=q
    # Polynomial decomposition: scaled gradients of P_(k+1), plus X^perp P_(k-1).
    G=np.zeros((2*m,len(pp)-1)); lookup={a:i for i,a in enumerate(p)}
    for j,(a,b) in enumerate(pp[1:]):
        if a: G[lookup[a-1,b],j]=a
        if b: G[m+lookup[a,b-1],j]=b
    C=np.zeros((2*m,nc))
    for j,(a,b) in enumerate(powers(k-1)):
        C[lookup[a,b+1],j]=-1; C[m+lookup[a+1,b],j]=1
    MV=np.kron(np.eye(2),M); C-=G@np.linalg.solve(G.T@MV@G,G.T@MV@C)
    # All moments scaled by h: edge integral; interior integral / h.
    D=np.zeros((nd,2*m)); F=np.zeros((len(pp),nd)); z,wt=leggauss(k+3); t=(z+1)/2; wt=wt/2; L=legvander(z,k)
    for i,(a,b) in enumerate(zip(v,np.roll(v,-1,axis=0))):
        edge=b-a; length=np.linalg.norm(edge); normal=np.array([edge[1],-edge[0]])/length
        qe=poly((a+t[:,None]*edge-c)/h,p); Qe=poly((a+t[:,None]*edge-c)/h,pp); sl=slice(i*(k+1),(i+1)*(k+1))
        D[sl]=length*L.T@(wt[:,None]*np.hstack([normal[0]*qe,normal[1]*qe]))
        F[:,sl]=(Qe.T@(wt[:,None]*L))*np.arange(1,2*k+2,2)
    start=e*(k+1); D[start:start+ng]=G[:,:ng].T@MV/h; D[start+ng:]=C.T@MV/h
    H=F[:m].copy(); H[1:,start:start+ng]-=np.eye(ng)
    moments=F[1:]-Q[:,1:].T@(w[:,None]*q)@np.linalg.solve(M,H)
    # moments are physical gradient moments; multiply by h to get scaled gradients.
    R=np.vstack([h*moments,h*np.eye(nd)[start+ng:]])
    P=np.linalg.solve(np.column_stack([G,C]).T@MV,R)
    defect=np.linalg.norm(P@D-np.eye(2*m),np.inf)
    if defect>1e-6: raise RuntimeError(f'Polynomial reproduction failed: {defect}')
    Z=np.eye(nd)-D@P; S=Z.T@Z
    B=np.kron(np.eye(2),H); mass=np.kron(np.eye(2),M)
    # Projected tensor basis and velocity basis at quadrature points.
    W=np.einsum('xij,jl->xil',V,P); T=np.zeros((len(x),4,2*nd)); T[:,:2,:nd]=W; T[:,2:,nd:]=W
    U=np.zeros((len(x),4,2*m)); U[:,0,:m]=q; U[:,2,m:]=q
    AA=np.kron(np.eye(2),S)+np.einsum('xai,ab,xbj,x->ij',T,J,T,w,optimize=True)
    CC=np.einsum('xai,ab,xbj,x->ij',T,J,U,w,optimize=True)
    trace=np.einsum('xi,x->i',T[:,0]+T[:,3],w)
    f=np.array([exact(*a)[3] for a in x]); rhs=-np.einsum('xij,xi,x->j',V,f,w)
    return AA,B,CC,mass,trace,rhs,P,c,h,A,defect

def solve(n,k,kind,seed):
    v,cells=mesh(n,kind,seed); m=len(powers(k)); ni=m-1+k*(k+1)//2; edges={}; counts=Counter(); loc=[]
    for cell in cells:
        ids=[]; signs=[]
        for a,b in zip(cell,cell[1:]+cell[:1]):
            key=tuple(sorted((a,b))); counts[key]+=1; idx=edges.setdefault(key,len(edges)); ids.extend(idx*(k+1)+np.arange(k+1)); signs.extend(np.ones(k+1) if (a,b)==key else (-1.)**(np.arange(k+1)+1))
        loc.append((ids,signs))
    for (a,b),count in counts.items():
        if count==1 and not np.any(np.isclose(v[a],v[b]) & np.isclose(abs(v[a]),1)): raise RuntimeError('Unmatched interior edge')
        if count>2: raise RuntimeError('Nonmanifold mesh')
    ne=len(edges)*(k+1); row=ne+ni*len(cells); ns=2*row; size=ns+2*m*len(cells)+1
    rr=[];cc=[];dd=[]; rhs=np.zeros(size); data=[]
    def add(i,j,a):
        rr.extend(np.repeat(i,len(j))); cc.extend(np.tile(j,len(i))); dd.extend(a.ravel())
    for i,cell in enumerate(cells):
        AA,B,C,M,L,f,P,c,h,A,defect=local(v[cell],k); ed,sg=loc[i]; one=np.r_[ed,np.arange(ne+i*ni,ne+(i+1)*ni)].astype(int); idx=np.r_[one,one+row]; s=np.tile(np.r_[sg,np.ones(ni)],2); vi=ns+2*m*i+np.arange(2*m)
        add(idx,idx,s[:,None]*AA*s); add(idx,vi,s[:,None]*(B.T+C)); add(vi,idx,B*s); add(vi,vi,-M); add(idx,[size-1],(s*L)[:,None]); add([size-1],idx,(s*L)[None,:]); rhs[vi]=f
        data.append((cell,idx,s,vi,P,c,h,A,defect))
    K=coo_matrix((dd,(rr,cc)),shape=(size,size)).tocsc(); sol=spsolve(K,rhs)
    if not np.all(np.isfinite(sol)): raise RuntimeError('Nonfinite solution')
    err=np.zeros(3); norm=np.zeros(3); samples=[]; pm=0.; area=0.
    for cell,idx,s,vi,P,c,h,A,_ in data:
        nd=len(idx)//2; sig=np.stack([P@(s[:nd]*sol[idx[:nd]]),P@(s[nd:]*sol[idx[nd:]])]); vel=sol[vi].reshape(2,m); x,w=quad(v[cell],c,8); q=poly((x-c)/h,powers(k)); sh=np.stack([q@sig[0,:m],q@sig[0,m:],q@sig[1,:m],q@sig[1,m:]],axis=1).reshape(-1,2,2); uh=q@vel.T; ph=-.5*(np.trace(sh,axis1=1,axis2=2)+uh[:,0]); pm+=w@ph; area+=w.sum(); samples.append((x,w,sh,uh,ph))
    for x,w,sh,uh,ph in samples:
        for j,pt in enumerate(x):
            u,p,s,_=exact(*pt); err+=w[j]*np.array([np.sum((sh[j]-s)**2),np.sum((uh[j]-u)**2),(ph[j]-pm/area-p)**2]); norm+=w[j]*np.array([np.sum(s*s),u@u,p*p])
    return max(d[6] for d in data),np.sqrt(err/norm),len(cells),size,max(d[-1] for d in data),np.linalg.norm(K@sol-rhs,np.inf)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--N',nargs='+',type=int,default=[4,8,16]); ap.add_argument('--k',nargs='+',type=int,choices=[0,1,2,3],default=[0,1,2]); ap.add_argument('--grid',nargs='+',choices=['voronoi','square','triangle','hexagon','nonconvex'],default=['voronoi','square','triangle','hexagon','nonconvex']); ap.add_argument('--seed',type=int,default=2026); ap.add_argument('--output-dir',default='oseen_vem_results'); args=ap.parse_args()
    if min(args.N)<2 or len(set(args.N))!=len(args.N): ap.error('Use distinct N >= 2')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    root=Path(args.output_dir); root.mkdir(parents=True,exist_ok=True); summary=[]; labels=['Projected pseudostress','Velocity','Pressure']; names=['pseudostress','velocity','pressure']; titles={'voronoi':'Voronoi meshes','square':'Square meshes','triangle':'Triangular meshes','hexagon':'Hexagonal meshes','nonconvex':'Non-convex meshes'}
    all_rows=[]
    for kind in args.grid:
        for k in args.k:
            folder=root/kind/f'k{k}'; folder.mkdir(parents=True,exist_ok=True); rows=[]
            for n in sorted(args.N):
                h,e,nc,nd,defect,res=solve(n,k,kind,args.seed); rows.append([n,h,*e,nc,nd,defect,res]); print(kind,k,n,rows[-1],flush=True)
            if kind=='nonconvex':
                from matplotlib.collections import PolyCollection
                for n in sorted(args.N):
                    vertices,cells=mesh(n,kind,args.seed)
                    fig,ax=plt.subplots(figsize=(6,6)); ax.add_collection(PolyCollection([vertices[cell] for cell in cells],facecolors='none',edgecolors='black',linewidths=.6)); ax.autoscale_view(); ax.set_aspect('equal'); ax.set_axis_off(); ax.set_title(f'{titles[kind]}, k = {k}'); fig.tight_layout()
                    fig.savefig(folder/f'mesh_N{n:03d}.png',dpi=200); plt.close(fig)
            a=np.array(rows); h=a[:,1]; errors=a[:,2:5]; rates=[np.polyfit(np.log(h),np.log(e),1)[0] if len(h)>1 and np.all(e>0) else np.nan for e in errors.T]
            with (folder/'errors.csv').open('w') as f:
                wr=csv.writer(f); wr.writerow(['N','h_max','e_sigma','e_u','e_p','cells','dofs','projection_defect','residual']); wr.writerows(rows)
            # MATLAB exports: coarse to fine, full double precision.
            table=a[:,:5]
            np.savetxt(folder/'errors_matlab.txt',table,fmt=['%d']+['%.17e']*4,header='N h_max e_sigma e_u e_p',comments='% ')
            savemat(folder/'errors.mat',{'N':a[:,0].astype(int),'h_max':h,'e_sigma':errors[:,0],'e_u':errors[:,1],'e_p':errors[:,2],'error_table':table,'rates':np.array(rates),'k':k,'mesh':kind,'seed':args.seed},oned_as='column')
            all_rows.extend([[kind,k,*r[:5]] for r in rows])
            summary.append([kind,k,*rates]);
            for fields,name in [(range(3),'convergence')]+[([j],names[j]) for j in range(3)]:
                fig,ax=plt.subplots(figsize=(7,5));
                for j in fields: ax.loglog(h,errors[:,j],'-o',label=f'{labels[j]} (rate {rates[j]:.2f})')
                ax.loglog(h,errors[0,list(fields)[0]]*(h/h[0])**(k+1),'k--',label=rf'$O(h^{{{k+1}}})$'); ax.set(xlabel=r'$h_{\max}$',ylabel=r'Relative $L^2$ error',title=f'{titles[kind]}, k = {k}'); ax.grid(True,which='both',alpha=.3); ax.legend(); fig.tight_layout()
                for ext in ['png','pdf']: fig.savefig(folder/f'{name}.{ext}',dpi=200)
                plt.close(fig)
    with (root/'convergence_orders.csv').open('w') as f:
        wr=csv.writer(f); wr.writerow(['mesh','k','pseudostress','velocity','pressure']); wr.writerows(summary)
    with (root/'all_errors.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['mesh','k','N','h_max','e_sigma','e_u','e_p']); wr.writerows(all_rows)
if __name__=='__main__': main()
