import heapq
import random


def topk(nums, k):
    n = len(nums)
    nums = nums[:]
    target = k - 1

    def partition(left, right):
        pivot_idx = random.randint(left, right)
        nums[left], nums[pivot_idx] = nums[pivot_idx], nums[left]
        pivot = nums[left]

        i, j = left, right
        while i < j:
            while i < j and nums[j] <= pivot:
                j -= 1
            while i < j and nums[i] >= pivot:
                i += 1
            if i < j:
                nums[i], nums[j] = nums[j], nums[i]

        nums[left], nums[i] = nums[i], nums[left]
        return i

    left, right = 0, n - 1
    while True:
        p = partition(left, right)
        if p == target:
            break
        elif p < target:
            left = p + 1
        else:
            right = p - 1

    return sorted(nums[:k], reverse=True)


def topk_heap(nums, k):
    min_heap = []
    for x in nums:
        if len(min_heap) < k:
            heapq.heappush(min_heap, x)
        elif x > min_heap[0]:
            heapq.heapreplace(min_heap, x)

    res = []
    while min_heap:
        res.append(heapq.heappop(min_heap))
    res.reverse()
    return res


if __name__ == "__main__":
    nums = [1, 4, 7, 8, 2, 3, 5]
    target = 4
    # print(topk(nums, target))
    print(topk_heap(nums, target))
