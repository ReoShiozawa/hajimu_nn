#pragma once
#include <cstring>

// ONNX IR 8 / opset 17。使用する protobuf は非負整数と長さ付きフィールドのみ。
// 入力と重みをいずれも倍精度にして、標準化と回帰の逆変換もグラフに含める。
namespace model_export {
static string varint(size_t n){
    string out;
    while(n>=128){out.push_back(char(128|(n&127)));n>>=7;}
    out.push_back(char(n));
    return out;
}
static string field(int n,size_t v){ return varint(n*8)+varint(v); }
static string field(int n,const string& v){ return varint(n*8+2)+varint(v.size())+v; }

static string port(string name,int width,bool batch=true){
    string shape=batch?field(1,field(2,string("N"))):"";
    shape+=field(1,field(1,width));
    return field(1,name)+field(2,field(1,field(1,11)+field(2,shape)));
}
static string tensor(string name,const double* data,int cols,int rows=0){
    string body=rows?field(1,rows):"";
    body+=field(1,cols)+field(2,11)+field(8,name);
    string raw;
    static_assert(sizeof(double)==8 && numeric_limits<double>::is_iec559);
    for(int i=0;i<cols*max(1,rows);++i){
        uint64_t bits;
        memcpy(&bits,data+i,8);
        for(int j=0;j<8;++j) raw.push_back(char((bits>>(8*j))&255));
    }
    return field(5,body+field(9,raw));
}
static string node(string type,initializer_list<string> inputs,string output){
    string body;
    for(auto& input:inputs) body+=field(1,input);
    return field(1,body+field(2,output)+field(4,type));
}
static string encode(const Network& m){
    string graph=field(2,string("hajimu_nn"))+field(11,port("X",m.width()));
    graph+=tensor("mean",m.centers.data(),m.width())+tensor("sd",m.scales.data(),m.width());
    graph+=node("Sub",{"X","mean"},"centered")+node("Div",{"centered","sd"},"scaled");
    string input="scaled";
    for(size_t i=0;i<m.layers.size();++i){
        auto& l=m.layers[i];
        auto id=to_string(i);
        graph+=tensor("w"+id,l.w.data(),l.out,l.in)+tensor("b"+id,l.w.data()+l.bias(),l.out);
        graph+=node("Gemm",{input,"w"+id,"b"+id},"z"+id);
        input="z"+id;
        if(i+1<m.layers.size()){
            graph+=node(m.relu?"Relu":"Tanh",{input},"h"+id);
            input="h"+id;
        }
    }
    if(m.labels.empty()){
        graph+=tensor("spread",&m.spread,1)+tensor("offset",&m.intercept,1);
        graph+=node("Mul",{input,"spread"},"raw")+node("Add",{"raw","offset"},"Y");
        graph+=field(12,port("Y",1));
    }else{
        graph+=node("Softmax",{input},"probabilities");
        graph+=tensor("labels",m.labels.data(),m.outputs());
        graph+=field(12,port("probabilities",m.outputs()))+field(12,port("labels",m.outputs(),false));
    }
    return field(1,8)+field(7,graph)+field(8,field(2,17));
}
}
