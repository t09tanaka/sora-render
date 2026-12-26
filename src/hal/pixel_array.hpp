// The pixels of a finished image. They may lie in memory that the GPU shares with the host: handing them
// over then copies nothing, and the memory goes back when the last array that shows it is gone.
#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>

namespace sora::hal {

// Copies of an array show the same pixels.
template <class T>
class PixelArray {
public:
    PixelArray() = default;
    PixelArray(const PixelArray&) = default;
    PixelArray& operator=(const PixelArray&) = default;
    // Leaves `other` empty.
    PixelArray(PixelArray&& other) noexcept
        : data_(std::move(other.data_)),
          size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {}
    PixelArray& operator=(PixelArray&& other) noexcept {
        PixelArray taken(std::move(other));
        std::swap(data_, taken.data_);
        std::swap(size_, taken.size_);
        std::swap(capacity_, taken.capacity_);
        return *this;
    }

    // Room for `size` pixels with unspecified contents. Memory that no other array shows is used again.
    void resize(std::size_t size) {
        if (size > capacity_ || data_.use_count() != 1) {
            data_ = std::shared_ptr<T>(new T[size], std::default_delete<T[]>());
            capacity_ = size;
        }
        size_ = size;
    }
    void assign(std::size_t size, const T& value) {
        resize(size);
        std::fill_n(data(), size, value);
    }
    // Shows memory that belongs to somebody else and that `data` keeps alive.
    void share(std::shared_ptr<T> data, std::size_t size) {
        data_ = std::move(data);
        size_ = capacity_ = size;
    }

    T* data() { return data_.get(); }
    const T* data() const { return data_.get(); }
    std::size_t size() const { return size_; }
    std::size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }
    T* begin() { return data(); }
    T* end() { return data() + size_; }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size_; }
    T& operator[](std::size_t i) { return data()[i]; }
    const T& operator[](std::size_t i) const { return data()[i]; }

    friend bool operator==(const PixelArray& a, std::span<const T> b) {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
    }
    friend bool operator==(const PixelArray& a, const PixelArray& b) { return a == std::span<const T>(b); }

private:
    std::shared_ptr<T> data_;
    std::size_t size_ = 0, capacity_ = 0;
};

}  // namespace sora::hal
