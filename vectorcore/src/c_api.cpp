#include "vectorcore.hpp"
#include <exception>
#include <string>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
static thread_local std::string last_error;
extern "C" {
EXPORT const char* vc_error(){return last_error.c_str();}
EXPORT void* vc_create(size_t dim,size_t m,size_t ef){try{return new vc::Index(dim,m,ef);}catch(const std::exception& e){last_error=e.what();return nullptr;}}
EXPORT void* vc_create_config(size_t dim,size_t m,size_t ef,int diversity){try{return new vc::Index(dim,m,ef,42,diversity!=0);}catch(const std::exception& e){last_error=e.what();return nullptr;}}
EXPORT void vc_destroy(void* p){delete static_cast<vc::Index*>(p);}
EXPORT int vc_upsert(void* p,uint64_t id,const float* v,size_t n){try{static_cast<vc::Index*>(p)->upsert(id,vc::Vec(v,v+n));return 0;}catch(const std::exception& e){last_error=e.what();return -1;}}
EXPORT int vc_erase(void* p,uint64_t id){try{return static_cast<vc::Index*>(p)->erase(id)?1:0;}catch(const std::exception& e){last_error=e.what();return -1;}}
EXPORT int64_t vc_search(void* p,const float* q,size_t n,size_t k,int approx,size_t ef,uint64_t* ids,double* scores){
    try{auto hits=static_cast<vc::Index*>(p)->search(vc::Vec(q,q+n),k,approx!=0,ef);for(size_t i=0;i<hits.size();++i){ids[i]=hits[i].id;scores[i]=hits[i].score;}return static_cast<int64_t>(hits.size());}catch(const std::exception& e){last_error=e.what();return -1;}
}
}
