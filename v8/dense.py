from optics import *
# More local orientation information and stroke junctions.
def descriptor(tiles):
    n=len(tiles)
    a=np.pad(tiles.astype('f').reshape(-1,28,28),((0,0),(2,2),(2,2))).reshape(-1,32)/255.
    blur=cv2.GaussianBlur(a,(5,5),.64)
    dx=cv2.Sobel(blur,cv2.CV_32F,1,0,ksize=3)
    dy=cv2.Sobel(blur,cv2.CV_32F,0,1,ksize=3)
    strength=np.maximum(np.hypot(dx,dy),.01)
    D=[dx,dy,(dx+dy)*.707107,(dx-dy)*.707107]
    H=[(np.clip(sign*z/strength-.64,0,.36)**1.1*strength**.72) for z in D for sign in (1,-1)]
    blur2=lambda p,sig=1.41:cv2.GaussianBlur(p,(7,7),sig)
    def pool(p,g):
        return cv2.resize(p,(g,n*g),interpolation=cv2.INTER_AREA).reshape(n,g*g)
    A=np.concatenate([pool(blur2(p,1.01),12) for p in H],1)
    # Gradient pairs encode corners and crossing strokes without a learned convolution.
    B=[blur2(h,1.30) for h in H]
    corners=[]
    for i,j in [(0,2),(0,3),(1,2),(1,3),(0,1),(2,3),(4,5),(6,7),(4,6),(4,7),(5,6),(5,7)]:
        corners.append(pool(B[i]*B[j],7))
    # Extra cross-correlations distinguish the side of a short stroke relative to a long one.
    for i,j,dy,dx in [(0,2,2,-2),(0,3,-2,-2),(1,2,2,2),(1,3,-2,2),(2,3,4,0),(0,1,0,4)]:
        neighbor=np.roll(B[j].reshape(n,32,32),(dy,dx),axis=(1,2)).reshape(-1,32)
        corners.append(pool(B[i]*neighbor,7))
    C=np.concatenate(corners,1)
    f=pool(blur2(a,.95),14)
    return np.hstack((units(A**.62),.95*units(C**.39),.37*units(f-f.mean(1,keepdims=True)*.78)))
def accumulate():
    start=time.perf_counter()
    # Classical estimates of means and within-symbol scatter, using an equal weight per face.
    num=0
    for j,face in enumerate(FACES):
        if not (fast.base.FONTS/face[0]).exists():continue
        book=renderbook(face)
        if np.count_nonzero(book[:len(KS)].max((1,2)))<2250:continue
        settings=[(0,1.06,22),(1,1.28,18),(2,1.38,25),(1,1.82,22)]
        for t,(d,s,n) in enumerate(settings):
            tiles=simulate(book,d,s,n,1236+j*9+t)
            x=descriptor(tiles)
            if num==0:
                M,D=x.shape
                sums=np.zeros((M,D),'d');cross=np.zeros((D,D),'d');ct=np.zeros(M,'d')
            sums+=x
            ct+=book.max((1,2))>0
            cross+=x.T@x
            num+=1
        print(face,round(time.perf_counter()-start,2),flush=True)
    mu=sums/np.maximum(ct,1)[:,None]
    Sw=(cross-sums.T@mu)/ct.sum()
    eig,U=np.linalg.eigh(Sw)
    np.savez(OUT/'dense.npz',mu=mu.astype('f'),eig=eig.astype('f'),U=U.astype('f'))
    print('done',time.perf_counter()-start)
if __name__=='__main__':accumulate()

