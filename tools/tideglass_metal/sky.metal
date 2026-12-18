// Periodic advection in sky coordinates, shared by reflected and direct rays.
float lattice(int2 cell) {
    uint v = uint(cell.x)*0x9e3779b9u + uint(cell.y)*0x85ebca6bu;
    v = (v ^ (v>>16))*0x7feb352du;
    return float(v ^ (v>>15)) / 4294967296.f;
}

float vapor(float2 p) {
    int2 cell = int2(floor(p));
    float2 w = smoothstep(0.f,1.f,fract(p));
    return mix(mix(lattice(cell),lattice(cell+int2(1,0)),w.x),
               mix(lattice(cell+int2(0,1)),lattice(cell+1),w.x),w.y);
}

float cirrus(float u, float h, float t) {
    float2 p = float2(5*u,32*h) + float2(0.32f*sin(t),0.13f*cos(t));
    p.y += 1.7f*vapor(p*0.63f);
    float density = 0, weight = 0.52f;
    for (int i=0; i<6; ++i) {
        density += weight*vapor(p);
        p = float2(1.72f*p.x-1.03f*p.y,1.03f*p.x+1.72f*p.y)+17.f;
        weight *= 0.51f;
    }
    return smoothstep(0.37f,0.75f,density);
}
