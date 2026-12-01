#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T> T info(VkStructureType type) { T value{}; value.sType = type; return value; }
void checked(VkResult result, const char *operation) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(operation) + " VkResult=" + std::to_string(result));
}
std::string quoted(const std::string &value) {
    std::ostringstream result;
    result << '"';
    for (unsigned char c : value) {
        if (c == '\\' || c == '"') result << '\\' << char(c);
        else if (c == '\n') result << "\\n";
        else if (c == '\r') result << "\\r";
        else if (c >= 32) result << char(c);
    }
    result << '"';
    return result.str();
}

struct Parameters { std::array<float, 4> color; float depth; };
struct Image { VkImage handle{}; VkDeviceMemory memory{}; VkImageView view{}; VkDeviceSize allocation{}; uint32_t type{}; };

class Probe {
public:
    uint32_t width = 257, height = 193, layers = 128, passes = 4, samples = 11, warmup = 3, warmup_ms = 0, cycles = 5;
    uint32_t mip_level = 0, array_layer = 0;
    bool validation = false, host_images = false, dedicated_images = true;
    std::string mode = "correctness", workload = "depth-overdraw";
    std::filesystem::path directory, output;
    std::atomic<uint32_t> validation_errors{}, validation_warnings{};
    uint64_t checks{}, failures{}, color_failures{}, depth_failures{}, guard_failures{};
    std::string first_failure;
    std::vector<double> gpu_ms, submit_wait_ms;
    uint32_t completed_cycles{};
    uint64_t actual_warmup_submissions{};
    double warmup_elapsed_ms{}, warmup_gpu_ms{};

    ~Probe() {
        if (device) {
            vkDeviceWaitIdle(device);
            if (readback_mapping) vkUnmapMemory(device, readback_memory);
            if (readback) vkDestroyBuffer(device, readback, nullptr);
            if (readback_memory) vkFreeMemory(device, readback_memory, nullptr);
            if (query_pool) vkDestroyQueryPool(device, query_pool, nullptr);
            if (pipeline_color) vkDestroyPipeline(device, pipeline_color, nullptr);
            if (pipeline_depth) vkDestroyPipeline(device, pipeline_depth, nullptr);
            if (pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (framebuffer_color) vkDestroyFramebuffer(device, framebuffer_color, nullptr);
            if (framebuffer_depth) vkDestroyFramebuffer(device, framebuffer_depth, nullptr);
            for (auto pass : {render_clear, render_load, render_color}) if (pass) vkDestroyRenderPass(device, pass, nullptr);
            for (auto image : {color, depth}) {
                if (image.view) vkDestroyImageView(device, image.view, nullptr);
                if (image.handle) vkDestroyImage(device, image.handle, nullptr);
                if (image.memory) vkFreeMemory(device, image.memory, nullptr);
            }
            if (fence) vkDestroyFence(device, fence, nullptr);
            if (command_pool) vkDestroyCommandPool(device, command_pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger && destroy_debug) destroy_debug(instance, messenger, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void initialize() {
        if (!GetEnvironmentVariableA("VK_DRIVER_FILES", nullptr, 0) && !GetEnvironmentVariableA("VK_ICD_FILENAMES", nullptr, 0))
            throw std::runtime_error("Explicit VK_DRIVER_FILES or VK_ICD_FILENAMES is required");
        auto application = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        application.pApplicationName = "NVK image auxiliary correctness and timing";
        application.apiVersion = VK_API_VERSION_1_2;
        const char *layer = "VK_LAYER_KHRONOS_validation";
        const char *extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        auto debug = info<VkDebugUtilsMessengerCreateInfoEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
        debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debug.pfnUserCallback = callback;
        debug.pUserData = this;
        auto create = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        create.pApplicationInfo = &application;
        if (validation) {
            create.enabledLayerCount = 1; create.ppEnabledLayerNames = &layer;
            create.enabledExtensionCount = 1; create.ppEnabledExtensionNames = &extension; create.pNext = &debug;
        }
        checked(vkCreateInstance(&create, nullptr, &instance), "vkCreateInstance");
        if (validation) {
            auto create_debug = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
            destroy_debug = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            if (!create_debug || !destroy_debug) throw std::runtime_error("Debug utils unavailable");
            checked(create_debug(instance, &debug, nullptr, &messenger), "vkCreateDebugUtilsMessengerEXT");
        }
        uint32_t count{};
        checked(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices count");
        std::vector<VkPhysicalDevice> devices(count);
        checked(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
        for (auto candidate : devices) {
            auto driver = info<VkPhysicalDeviceDriverProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES);
            auto properties2 = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
            properties2.pNext = &driver;
            vkGetPhysicalDeviceProperties2(candidate, &properties2);
            if (driver.driverID == VK_DRIVER_ID_MESA_NVK) {
                physical = candidate; properties = properties2.properties;
                driver_name = driver.driverName; driver_info = driver.driverInfo; driver_id = driver.driverID;
                break;
            }
        }
        if (!physical) throw std::runtime_error("Selected ICD did not expose driverID MESA_NVK");
        vkGetPhysicalDeviceMemoryProperties(physical, &memory_properties);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        family = UINT32_MAX;
        for (uint32_t i = 0; i < count; ++i) if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && families[i].timestampValidBits) {
            family = i; timestamp_bits = families[i].timestampValidBits; break;
        }
        if (family == UINT32_MAX) throw std::runtime_error("Graphics queue with timestamps unavailable");
        float priority = 1;
        auto queue_create = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        queue_create.queueFamilyIndex = family; queue_create.queueCount = 1; queue_create.pQueuePriorities = &priority;
        auto device_create = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        device_create.queueCreateInfoCount = 1; device_create.pQueueCreateInfos = &queue_create;
        checked(vkCreateDevice(physical, &device_create, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pool.queueFamilyIndex = family; pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        checked(vkCreateCommandPool(device, &pool, nullptr, &command_pool), "vkCreateCommandPool");
        auto command_allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        command_allocate.commandPool = command_pool; command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; command_allocate.commandBufferCount = 1;
        checked(vkAllocateCommandBuffers(device, &command_allocate, &command), "vkAllocateCommandBuffers");
        auto fence_create = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        checked(vkCreateFence(device, &fence_create, nullptr, &fence), "vkCreateFence");
        auto query = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        query.queryType = VK_QUERY_TYPE_TIMESTAMP; query.queryCount = 2;
        checked(vkCreateQueryPool(device, &query, nullptr, &query_pool), "vkCreateQueryPool");
        color = image(VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        depth = image(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        render_clear = render_pass(true, false);
        render_load = render_pass(true, true);
        render_color = render_pass(false, false);
        framebuffer_depth = framebuffer(render_clear, true);
        framebuffer_color = framebuffer(render_color, false);
        auto range = VkPushConstantRange{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Parameters)};
        auto layout = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        layout.pushConstantRangeCount = 1; layout.pPushConstantRanges = &range;
        checked(vkCreatePipelineLayout(device, &layout, nullptr, &pipeline_layout), "vkCreatePipelineLayout");
        pipeline_depth = pipeline(render_clear, true);
        pipeline_color = pipeline(render_color, false);
        create_readback();
        begin();
        transition(color.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        transition(depth.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        begin_pass(render_clear, true);
        vkCmdEndRenderPass(command);
        end_submit();
    }

    void correctness() {
        for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
            begin();
            begin_pass(render_clear, true);
            draw(pipeline_depth, {1, 0, 0, 1}, 0.25f, {0, 0, width / 2, height});
            vkCmdEndRenderPass(command);
            begin_pass(render_load, true);
            draw(pipeline_depth, {0, 1, 0, 1}, 0.75f, {0, 0, width, height});
            vkCmdEndRenderPass(command);
            begin_pass(render_load, true);
            draw(pipeline_depth, {0, 0, 1, 1}, 0.5f, {0, 0, width, height / 2});
            vkCmdEndRenderPass(command);
            begin_pass(render_load, true);
            draw(pipeline_depth, {1, 0, 1, 1}, 0.875f, {0, 0, width, height});
            vkCmdEndRenderPass(command);
            copy_readback();
            end_submit();
            verify(true);
            ++completed_cycles;
            if (failures) break;
        }
    }

    void performance() {
        begin();
        vkCmdResetQueryPool(command, query_pool, 0, 2);
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool, 0);
        for (uint32_t pass = 0; pass < passes; ++pass) {
            if (workload == "depth-overdraw") {
                begin_pass(render_clear, true);
                draw(pipeline_depth, {0, 1, 0, 1}, 0.125f, {0, 0, width, height});
                for (uint32_t layer = 0; layer < layers / 2; ++layer)
                    draw(pipeline_depth, {1, 0, 0, 1}, 0.875f, {0, 0, width, height});
                vkCmdEndRenderPass(command);
                begin_pass(render_load, true);
                for (uint32_t layer = layers / 2; layer < layers; ++layer)
                    draw(pipeline_depth, {1, 0, 0, 1}, 0.875f, {0, 0, width, height});
                vkCmdEndRenderPass(command);
            } else {
                begin_pass(render_color, false);
                for (uint32_t layer = 0; layer < layers; ++layer)
                    draw(pipeline_color, {float(layer & 1), float(pass & 1), 0, 1}, 0.5f, {0, 0, width, height});
                vkCmdEndRenderPass(command);
            }
        }
        vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool, 1);
        checked(vkEndCommandBuffer(command), "vkEndCommandBuffer performance");
        auto measure = [&](bool sample) {
            auto start = std::chrono::steady_clock::now();
            submit();
            const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            uint64_t timestamps[2]{};
            checked(vkGetQueryPoolResults(device, query_pool, 0, 2, sizeof(timestamps), timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
            const uint64_t mask = timestamp_bits == 64 ? UINT64_MAX : (1ull << timestamp_bits) - 1;
            const uint64_t ticks = (timestamps[1] - timestamps[0]) & mask;
            const double milliseconds = double(ticks) * properties.limits.timestampPeriod / 1e6;
            if (!ticks || !std::isfinite(milliseconds) || milliseconds <= 0) throw std::runtime_error("Invalid GPU timestamp interval");
            if (sample) { gpu_ms.push_back(milliseconds); submit_wait_ms.push_back(wall); }
            else warmup_gpu_ms += milliseconds;
        };
        const auto warmup_start = std::chrono::steady_clock::now();
        while (actual_warmup_submissions < warmup || warmup_elapsed_ms < warmup_ms) {
            measure(false);
            ++actual_warmup_submissions;
            warmup_elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warmup_start).count();
        }
        for (uint32_t index = 0; index < samples; ++index) measure(true);
        begin();
        copy_readback();
        end_submit();
        verify(false);
        completed_cycles = 1;
    }

    std::string report(bool success, const std::string &error = {}) {
        auto array = [](const std::vector<double> &values) {
            std::ostringstream text; text.precision(9); text << '[';
            for (size_t i = 0; i < values.size(); ++i) { if (i) text << ','; text << values[i]; }
            text << ']'; return text.str();
        };
        double median{}, mean{}, stddev{}, minimum{}, maximum{};
        if (!gpu_ms.empty()) {
            auto sorted = gpu_ms; std::sort(sorted.begin(), sorted.end());
            median = sorted[sorted.size() / 2];
            if (sorted.size() % 2 == 0) median = (median + sorted[sorted.size() / 2 - 1]) / 2;
            mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
            for (auto value : sorted) stddev += (value - mean) * (value - mean);
            stddev = std::sqrt(stddev / sorted.size()); minimum = sorted.front(); maximum = sorted.back();
        }
        std::ostringstream text; text.precision(9);
        text << "{\"repository_policy_marker\":\"biblioklept\",\"success\":" << (success ? "true" : "false")
             << ",\"error\":" << quoted(error) << ",\"mode\":" << quoted(mode) << ",\"workload\":" << quoted(workload)
             << ",\"driver_id\":" << driver_id << ",\"driver_name\":" << quoted(driver_name) << ",\"driver_info\":" << quoted(driver_info)
             << ",\"device_name\":" << quoted(properties.deviceName) << ",\"device_id\":" << properties.deviceID
             << ",\"width\":" << width << ",\"height\":" << height << ",\"layers\":" << layers << ",\"passes\":" << passes
             << ",\"mip_level\":" << mip_level << ",\"array_layer\":" << array_layer
             << ",\"samples\":" << samples << ",\"warmup\":" << warmup << ",\"cycles\":" << cycles << ",\"completed_cycles\":" << completed_cycles
             << ",\"warmup_ms\":" << warmup_ms << ",\"actual_warmup_submissions\":" << actual_warmup_submissions
             << ",\"warmup_elapsed_ms\":" << warmup_elapsed_ms << ",\"warmup_gpu_ms\":" << warmup_gpu_ms
             << ",\"validation_enabled\":" << (validation ? "true" : "false") << ",\"validation_errors\":" << validation_errors.load()
             << ",\"validation_warnings\":" << validation_warnings.load() << ",\"checks\":" << checks << ",\"failures\":" << failures
             << ",\"color_failures\":" << color_failures << ",\"depth_failures\":" << depth_failures << ",\"guard_failures\":" << guard_failures
             << ",\"first_failure\":" << quoted(first_failure) << ",\"color_allocation_bytes\":" << color.allocation << ",\"depth_allocation_bytes\":" << depth.allocation
             << ",\"color_memory_type\":" << color.type << ",\"depth_memory_type\":" << depth.type
             << ",\"image_memory_mode\":" << quoted(host_images ? "host-visible-coherent" : "device-local-non-host-visible")
             << ",\"dedicated_images\":" << (dedicated_images ? "true" : "false")
             << ",\"timestamp_valid_bits\":" << timestamp_bits << ",\"timestamp_period_ns\":" << properties.limits.timestampPeriod
             << ",\"gpu_ms\":" << array(gpu_ms) << ",\"submit_wait_ms\":" << array(submit_wait_ms)
             << ",\"gpu_median_ms\":" << median << ",\"gpu_mean_ms\":" << mean << ",\"gpu_stddev_ms\":" << stddev
             << ",\"gpu_min_ms\":" << minimum << ",\"gpu_max_ms\":" << maximum << '}';
        return text.str();
    }

private:
    VkInstance instance{};
    VkDebugUtilsMessengerEXT messenger{};
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_debug{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    uint32_t driver_id{}, family{}, timestamp_bits{};
    std::string driver_name, driver_info;
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool command_pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    VkQueryPool query_pool{};
    Image color{}, depth{};
    VkRenderPass render_clear{}, render_load{}, render_color{};
    VkFramebuffer framebuffer_color{}, framebuffer_depth{};
    VkPipelineLayout pipeline_layout{};
    VkPipeline pipeline_color{}, pipeline_depth{};
    VkBuffer readback{};
    VkDeviceMemory readback_memory{};
    void *readback_mapping{};
    VkDeviceSize pixel_bytes{}, readback_bytes{}, color_offset = 256, depth_offset{};

    static VKAPI_ATTR VkBool32 VKAPI_CALL callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT *data, void *user) {
        auto &probe = *static_cast<Probe *>(user);
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ++probe.validation_errors;
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) ++probe.validation_warnings;
        std::fprintf(stderr, "validation: %s\n", data->pMessage);
        return VK_FALSE;
    }

    uint32_t memory_type(uint32_t bits, bool local) {
        for (uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            const auto flags = memory_properties.memoryTypes[i].propertyFlags;
            if (local ? (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                      : (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) return i;
        }
        throw std::runtime_error(local ? "Strict device-local image memory unavailable" : "Coherent readback memory unavailable");
    }

    Image image(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect) {
        Image value{};
        auto create = info<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        create.imageType = VK_IMAGE_TYPE_2D; create.format = format; create.extent = {width << mip_level, height << mip_level, 1};
        create.mipLevels = mip_level + 1; create.arrayLayers = array_layer + 1; create.samples = VK_SAMPLE_COUNT_1_BIT; create.tiling = VK_IMAGE_TILING_OPTIMAL;
        create.usage = usage; create.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        checked(vkCreateImage(device, &create, nullptr, &value.handle), "vkCreateImage");
        VkMemoryRequirements requirements{};
        vkGetImageMemoryRequirements(device, value.handle, &requirements);
        value.type = memory_type(requirements.memoryTypeBits, !host_images); value.allocation = requirements.size;
        auto dedicated = info<VkMemoryDedicatedAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
        dedicated.image = value.handle;
        auto allocate = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocate.pNext = dedicated_images ? &dedicated : nullptr; allocate.allocationSize = requirements.size; allocate.memoryTypeIndex = value.type;
        checked(vkAllocateMemory(device, &allocate, nullptr, &value.memory), "vkAllocateMemory dedicated image");
        checked(vkBindImageMemory(device, value.handle, value.memory, 0), "vkBindImageMemory");
        auto view = info<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        view.image = value.handle; view.viewType = VK_IMAGE_VIEW_TYPE_2D; view.format = format; view.subresourceRange = {aspect, mip_level, 1, array_layer, 1};
        checked(vkCreateImageView(device, &view, nullptr, &value.view), "vkCreateImageView");
        return value;
    }

    VkRenderPass render_pass(bool with_depth, bool load) {
        std::array<VkAttachmentDescription, 2> attachments{};
        attachments[0].format = VK_FORMAT_R8G8B8A8_UNORM; attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; attachments[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachments[1] = attachments[0]; attachments[1].format = VK_FORMAT_D32_SFLOAT;
        attachments[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL; attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{}; subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &color_ref; subpass.pDepthStencilAttachment = with_depth ? &depth_ref : nullptr;
        VkSubpassDependency dependency{}; dependency.srcSubpass = VK_SUBPASS_EXTERNAL; dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        auto create = info<VkRenderPassCreateInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO);
        create.attachmentCount = with_depth ? 2 : 1; create.pAttachments = attachments.data(); create.subpassCount = 1; create.pSubpasses = &subpass;
        create.dependencyCount = 1; create.pDependencies = &dependency;
        VkRenderPass result{}; checked(vkCreateRenderPass(device, &create, nullptr, &result), "vkCreateRenderPass"); return result;
    }

    VkFramebuffer framebuffer(VkRenderPass pass, bool with_depth) {
        VkImageView views[]{color.view, depth.view};
        auto create = info<VkFramebufferCreateInfo>(VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO);
        create.renderPass = pass; create.attachmentCount = with_depth ? 2 : 1; create.pAttachments = views; create.width = width; create.height = height; create.layers = 1;
        VkFramebuffer result{}; checked(vkCreateFramebuffer(device, &create, nullptr, &result), "vkCreateFramebuffer"); return result;
    }

    VkShaderModule shader(const char *name) {
        std::ifstream input(directory / name, std::ios::binary | std::ios::ate);
        if (!input) throw std::runtime_error(std::string("Missing shader ") + name);
        const auto length = static_cast<size_t>(input.tellg());
        if (!length || length % 4) throw std::runtime_error("Invalid SPIR-V size");
        std::vector<uint32_t> words(length / 4); input.seekg(0); input.read(reinterpret_cast<char *>(words.data()), length);
        auto create = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        create.codeSize = length; create.pCode = words.data(); VkShaderModule result{};
        checked(vkCreateShaderModule(device, &create, nullptr, &result), "vkCreateShaderModule"); return result;
    }

    VkPipeline pipeline(VkRenderPass pass, bool with_depth) {
        const VkShaderModule vertex = shader("fullscreen.vert.spv"), fragment = shader("solid.frag.spv");
        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        for (auto &stage : stages) { stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; stage.pName = "main"; }
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vertex;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = fragment;
        auto vertex_input = info<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
        auto assembly = info<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        auto viewport = info<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
        viewport.viewportCount = 1; viewport.scissorCount = 1;
        auto raster = info<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
        raster.polygonMode = VK_POLYGON_MODE_FILL; raster.cullMode = VK_CULL_MODE_NONE; raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; raster.lineWidth = 1;
        auto multisample = info<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        auto depth_state = info<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
        depth_state.depthTestEnable = with_depth; depth_state.depthWriteEnable = with_depth; depth_state.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blend{}; blend.colorWriteMask = 15;
        auto blending = info<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
        blending.attachmentCount = 1; blending.pAttachments = &blend;
        VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        auto dynamic = info<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
        dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = states;
        auto create = info<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
        create.stageCount = 2; create.pStages = stages.data(); create.pVertexInputState = &vertex_input; create.pInputAssemblyState = &assembly;
        create.pViewportState = &viewport; create.pRasterizationState = &raster; create.pMultisampleState = &multisample;
        create.pDepthStencilState = &depth_state; create.pColorBlendState = &blending; create.pDynamicState = &dynamic;
        create.layout = pipeline_layout; create.renderPass = pass;
        VkPipeline result{}; const auto status = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &create, nullptr, &result);
        vkDestroyShaderModule(device, vertex, nullptr); vkDestroyShaderModule(device, fragment, nullptr);
        checked(status, "vkCreateGraphicsPipelines"); return result;
    }

    void create_readback() {
        pixel_bytes = VkDeviceSize(width) * height * 4;
        depth_offset = color_offset + pixel_bytes + 256; readback_bytes = depth_offset + pixel_bytes + 256;
        auto create = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        create.size = readback_bytes; create.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        checked(vkCreateBuffer(device, &create, nullptr, &readback), "vkCreateBuffer readback");
        VkMemoryRequirements requirements{}; vkGetBufferMemoryRequirements(device, readback, &requirements);
        auto allocate = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocate.allocationSize = requirements.size; allocate.memoryTypeIndex = memory_type(requirements.memoryTypeBits, false);
        checked(vkAllocateMemory(device, &allocate, nullptr, &readback_memory), "vkAllocateMemory readback");
        checked(vkBindBufferMemory(device, readback, readback_memory, 0), "vkBindBufferMemory readback");
        checked(vkMapMemory(device, readback_memory, 0, readback_bytes, 0, &readback_mapping), "vkMapMemory readback");
    }

    void begin() {
        checked(vkResetCommandPool(device, command_pool, 0), "vkResetCommandPool");
        auto start = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        checked(vkBeginCommandBuffer(command, &start), "vkBeginCommandBuffer");
    }
    void submit() {
        checked(vkResetFences(device, 1, &fence), "vkResetFences");
        auto submission = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO); submission.commandBufferCount = 1; submission.pCommandBuffers = &command;
        checked(vkQueueSubmit(queue, 1, &submission, fence), "vkQueueSubmit");
        checked(vkWaitForFences(device, 1, &fence, VK_TRUE, 10000000000ull), "vkWaitForFences");
    }
    void end_submit() { checked(vkEndCommandBuffer(command), "vkEndCommandBuffer"); submit(); }
    void begin_pass(VkRenderPass pass, bool with_depth) {
        VkClearValue clears[2]{}; clears[0].color = {{0, 0, 0, 1}}; clears[1].depthStencil = {1, 0};
        auto start = info<VkRenderPassBeginInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO);
        start.renderPass = pass; start.framebuffer = with_depth ? framebuffer_depth : framebuffer_color;
        start.renderArea = {{0, 0}, {width, height}}; start.clearValueCount = with_depth ? 2 : 1; start.pClearValues = clears;
        vkCmdBeginRenderPass(command, &start, VK_SUBPASS_CONTENTS_INLINE);
        const VkViewport viewport{0, 0, float(width), float(height), 0, 1};
        vkCmdSetViewport(command, 0, 1, &viewport);
    }
    void draw(VkPipeline selected, std::array<float, 4> rgba, float z, std::array<uint32_t, 4> bounds) {
        Parameters parameters{rgba, z};
        const VkRect2D scissor{{int32_t(bounds[0]), int32_t(bounds[1])}, {bounds[2], bounds[3]}};
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_GRAPHICS, selected);
        vkCmdSetScissor(command, 0, 1, &scissor);
        vkCmdPushConstants(command, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(parameters), &parameters);
        vkCmdDraw(command, 3, 1, 0, 0);
    }
    void transition(VkImage selected, VkImageAspectFlags aspect, VkImageLayout old_layout, VkImageLayout new_layout) {
        auto barrier = info<VkImageMemoryBarrier>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER);
        barrier.oldLayout = old_layout; barrier.newLayout = new_layout; barrier.image = selected; barrier.subresourceRange = {aspect, mip_level, 1, array_layer, 1};
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.srcAccessMask = old_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
    void copy_readback() {
        vkCmdFillBuffer(command, readback, 0, readback_bytes, 0xa55a7e19u);
        auto memory = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; memory.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memory, 0, nullptr, 0, nullptr);
        transition(color.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(depth.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy copy{}; copy.bufferOffset = color_offset; copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip_level, array_layer, 1}; copy.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(command, color.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
        copy.bufferOffset = depth_offset; copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        vkCmdCopyImageToBuffer(command, depth.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
        transition(color.handle, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        transition(depth.handle, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; memory.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    void mismatch(const char *kind, uint64_t index, uint32_t expected, uint32_t actual) {
        ++failures;
        if (first_failure.empty()) first_failure = std::string(kind) + " index=" + std::to_string(index) + " expected=" + std::to_string(expected) + " actual=" + std::to_string(actual);
    }
    void verify(bool quadrant) {
        const auto *words = static_cast<const uint32_t *>(readback_mapping);
        const auto *colors = words + color_offset / 4;
        const auto *depths = words + depth_offset / 4;
        for (uint32_t y = 0; y < height; ++y) for (uint32_t x = 0; x < width; ++x) {
            const uint64_t index = uint64_t(y) * width + x;
            uint32_t expected_color{}; float expected_depth{};
            if (quadrant) {
                if (x < width / 2) { expected_color = 0xff0000ffu; expected_depth = 0.25f; }
                else if (y < height / 2) { expected_color = 0xffff0000u; expected_depth = 0.5f; }
                else { expected_color = 0xff00ff00u; expected_depth = 0.75f; }
            } else if (workload == "depth-overdraw") { expected_color = 0xff00ff00u; expected_depth = 0.125f; }
            else { expected_color = 0xff000000u | (((layers - 1) & 1) ? 255u : 0u) | (((passes - 1) & 1) ? 0xff00u : 0u); expected_depth = 1; }
            uint32_t expected_depth_word{}; std::memcpy(&expected_depth_word, &expected_depth, 4);
            ++checks;
            if (colors[index] != expected_color) { ++color_failures; mismatch("color", index, expected_color, colors[index]); }
            ++checks;
            if (depths[index] != expected_depth_word) { ++depth_failures; mismatch("depth", index, expected_depth_word, depths[index]); }
        }
        for (const auto range : {std::array<VkDeviceSize, 2>{0, color_offset}, {color_offset + pixel_bytes, depth_offset}, {depth_offset + pixel_bytes, readback_bytes}})
            for (VkDeviceSize offset = range[0]; offset < range[1]; offset += 4) {
                ++checks;
                if (words[offset / 4] != 0xa55a7e19u) { ++guard_failures; mismatch("guard", offset, 0xa55a7e19u, words[offset / 4]); }
            }
        if (mode == "correctness") {
            std::ofstream raw(output / ("readback-" + std::to_string(completed_cycles) + ".bin"), std::ios::binary);
            raw.write(static_cast<const char *>(readback_mapping), readback_bytes);
        }
    }
};

int main(int argc, char **argv) {
    Probe probe;
    probe.directory = std::filesystem::absolute(argv[0]).parent_path();
    probe.output = probe.directory;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            auto value = [&]() { if (++i >= argc) throw std::runtime_error("Missing argument value"); return std::string(argv[i]); };
            if (argument == "--validation") probe.validation = true;
            else if (argument == "--host-images") probe.host_images = true;
            else if (argument == "--no-dedicated") probe.dedicated_images = false;
            else if (argument == "--mode") probe.mode = value();
            else if (argument == "--workload") probe.workload = value();
            else if (argument == "--output") probe.output = value();
            else if (argument == "--width") probe.width = uint32_t(std::stoul(value()));
            else if (argument == "--height") probe.height = uint32_t(std::stoul(value()));
            else if (argument == "--mip-level") probe.mip_level = uint32_t(std::stoul(value()));
            else if (argument == "--array-layer") probe.array_layer = uint32_t(std::stoul(value()));
            else if (argument == "--layers") probe.layers = uint32_t(std::stoul(value()));
            else if (argument == "--passes") probe.passes = uint32_t(std::stoul(value()));
            else if (argument == "--samples") probe.samples = uint32_t(std::stoul(value()));
            else if (argument == "--warmup") probe.warmup = uint32_t(std::stoul(value()));
            else if (argument == "--warmup-ms") probe.warmup_ms = uint32_t(std::stoul(value()));
            else if (argument == "--cycles") probe.cycles = uint32_t(std::stoul(value()));
            else throw std::runtime_error("Unknown argument " + argument);
        }
        if (!probe.width || !probe.height || probe.width > 8192 || probe.height > 8192 || !probe.layers || !probe.passes || !probe.samples || !probe.cycles)
            throw std::runtime_error("Invalid nonzero workload dimensions/counts");
        if (probe.mip_level > 1 || probe.array_layer > 1) throw std::runtime_error("Mip level and array layer must be 0 or 1");
        if (probe.mode != "correctness" && probe.mode != "perf") throw std::runtime_error("Mode must be correctness or perf");
        if (probe.workload != "depth-overdraw" && probe.workload != "color-bandwidth") throw std::runtime_error("Unknown workload");
        std::filesystem::create_directories(probe.output);
        probe.initialize();
        if (probe.mode == "correctness") probe.correctness(); else probe.performance();
        const bool success = !probe.failures && !probe.validation_errors;
        const auto report = probe.report(success);
        std::ofstream(probe.output / "results.json") << report << '\n';
        std::printf("%s\n", report.c_str());
        return success ? 0 : 1;
    } catch (const std::exception &error) {
        const auto report = probe.report(false, error.what());
        if (std::filesystem::exists(probe.output)) std::ofstream(probe.output / "results.json") << report << '\n';
        std::fprintf(stderr, "%s\n", report.c_str());
        return 2;
    }
}
