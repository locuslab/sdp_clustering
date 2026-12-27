// c++ -std=c++14 tests/test_vertex_order.cpp src/cluster.cpp -o test_order && ./test_order
#include <algorithm>
#include <cstdlib>
#include <vector>
#include "../src/cluster.h"

void ring_reset(Ring *Q);

int main()
{
    const int n = 8;
    int vertices[n], present[n];
    Ring queue = {0, 0, 0, n, vertices, present};
    std::vector<int> first;
    srandom(1234);
    for (int run = 0; run < 256; ++run) {
        ring_reset(&queue);
        first.push_back(vertices[queue.front]);
        std::sort(vertices, vertices + n);
        for (int i = 0; i < n; ++i)
            if (vertices[i] != i) return 1;
    }

    // Previously only 0 and n-1 could ever be visited first.
    for (int v = 0; v < n; ++v)
        if (std::find(first.begin(), first.end(), v) == first.end()) return 2;

    srandom(1234);
    for (int expected : first) {
        ring_reset(&queue);
        if (vertices[queue.front] != expected) return 3;
    }
}
