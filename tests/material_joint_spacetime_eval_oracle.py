"""Independent four-way offline scoring on image and geometry-matched change domains."""
def scores(j,truth,images,eligible,point,joint,begin,end,radius):
    area=j['width']*j['height'];frames=j['frames']
    image=[0]*(25*(frames+1));temporal=[0]*len(image)
    def group(a,b):return 1 if a and b else 2 if b else 3 if a else 4
    def add(out,f,g,values):
        for start in (0,25*(f+1)):
            for at in (start,start+5*g):
                for k,v in enumerate(values):out[at+k]+=v
    def accept(r,i):return r[i] in (7,8)
    for i,ok in enumerate(eligible):
        if not ok:continue
        f=i//area;g=group(accept(point,i),accept(joint,i))
        values=[1]+[sum((data[3*i+c]-truth[3*i+c])**2 for c in range(3)) for data in images]
        add(image,f,g,values)
        if not begin<f<end or not j['ids'][i]:continue
        matches=[]
        for k in range((f-1)*area,f*area):
            if not eligible[k] or (j['ids'][k],j['faces'][k])!=(j['ids'][i],j['faces'][i]):continue
            d=sum((a-b)**2 for a,b in zip(j['chart'][3*i:3*i+3],j['chart'][3*k:3*k+3]))
            if d<radius**2:matches.append((d,k))
        if not matches:continue
        k=min(matches)[1];g=group(accept(point,i) or accept(point,k),accept(joint,i) or accept(joint,k))
        values=[1]+[sum(((data[3*i+c]-data[3*k+c])-(truth[3*i+c]-truth[3*k+c]))**2 for c in range(3)) for data in images]
        add(temporal,f,g,values)
    return image,temporal
