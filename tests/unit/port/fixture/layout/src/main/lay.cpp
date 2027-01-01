#include "game/lay.h"

#define LAY_AT 0xC

LayBase::~LayBase() {}

int LayBase::kind()
{
    return 1;
}

int LayLeaf::kind()
{
    return 2;
}

int LayFront::kind()
{
    return 3;
}

inline LayKeyed::~LayKeyed() {}

u32 LayKeyed::get()
{
    return value;
}

void *lay_alloc(u32 size)
{
    return ::operator new(size);
}

void *lay_other(u32 size)
{
    return ::operator new(size + 0x100);
}

template <class T> u32 lay_tmpl(LayLeaf *p, T n)
{
    return *(u32 *)((u8 *)p + 0xC) + (u32)n;
}

/* Each store at an offset of the console's layout, read back by the fields' names. */
extern "C" int lay_run(void)
{
    LayLeaf leaf;
    LayHolder holder;
    LayFront front;
    *(u16 *)((u8 *)&leaf + 4) = 5;
    *(u32 *)((u8 *)&leaf + 0xC) = 7;
    *(LayBase **)((char *)&leaf + 0x10) = &leaf;
    ((u8 *)&leaf)[0x15] = 9;
    *(float *)((u8 *)&leaf + 0x20) = 2.5f;
    ((u32 *)&holder)[3] = 11;
    *(u32 *)((u8 *)&front + 4) = 13;
    int ok = leaf.m_flags == 5 && leaf.count == 7 && leaf.link == &leaf && leaf.bytes[1] == 9 &&
             leaf.pos[2] == 2.5f && holder.pairs[1].b == 11 && front.a == 13 && leaf.kind() == 2 && front.kind() == 3;
    LayLeaf *made = (LayLeaf *)::operator new(0x24);
    made->pos[2] = 1.0f;
    LayPair *pairs = (LayPair *)lay_alloc(0x10);
    pairs[1].b = 3;
    LayPair *other = (LayPair *)lay_other(0x8);
    LayPair *others = (LayPair *)lay_other(0x18);
    ::operator delete(made);
    ::operator delete(pairs);
    ::operator delete(other);
    ::operator delete(others);
    return ok;
}

/* An offset into a pointer of no type, whose reader alone knows the record: none is run. */
static void *lay_entry(int index)
{
    (void)index;
    return 0;
}

extern "C" void lay_untyped(u32 value)
{
    *(u32 *)((u8 *)lay_entry(1) + 0x14) = value;
}

/* The offsets no name says on the host: none is run. */
struct LayOpaque;

extern "C" u32 lay_left(LayLeaf *leaf, LayBits *bits, LayOpaque *opaque)
{
    u32 sum = *(u16 *)((u8 *)leaf + 0x2);
    sum += *(u32 *)((u8 *)leaf + 0x8);
    sum += *((u8 *)leaf + 0x24);
    sum += *((u8 *)leaf + 0x30);
    sum += *((u8 *)bits + 1);
    sum += *((u8 *)leaf + LAY_AT);
    sum += lay_tmpl(leaf, 1);
    sum += *(u32 *)((u8 *)opaque + 4);
    return sum;
}
