// SPDX-License-Identifier: GPL-3.0-or-later
/* The kit's set-up (sonar/kit/dolphin_sdk/dolphin_sdk.h). */
#include "internal.h"

#include <sonar/base/config.h>
#include <sonar/base/sized.h>

#include <string.h>

static const sl_dolphin_sdk_desc default_desc = {SL_SIZE(sl_dolphin_sdk_desc),
                                                 .main_memory_size = SL_DSDK_MAIN_MEMORY_DEFAULT,
                                                 .aram_size = SL_DSDK_ARAM_DEFAULT, .disc = "game:"};
static sl_dolphin_sdk_desc kept;
static int started;
static sl_dolphin_sdk_dsp dsp;
static int have_dsp;

const sl_dolphin_sdk_desc* sl_dsdk_desc(void) { return started ? &kept : &default_desc; }

const sl_dolphin_sdk_dsp* sl_dsdk_dsp(void) { return have_dsp ? &dsp : NULL; }

sl_result sl_dolphin_sdk_init(const sl_dolphin_sdk_desc* desc) {
    if (started)
        return SL_ERROR_ALREADY_INITIALIZED;
    sl_dolphin_sdk_desc scratch;
    if (desc && !(desc = SL_SIZED_READ_GROWN(sl_dolphin_sdk_desc, card_views, desc, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    sl_dolphin_sdk_desc d = desc ? *desc : default_desc;
    if (d.main_memory_size == 0)
        d.main_memory_size = SL_DSDK_MAIN_MEMORY_DEFAULT;
    if (d.aram_size == 0)
        d.aram_size = SL_DSDK_ARAM_DEFAULT;
    if (d.disc == NULL)
        d.disc = default_desc.disc;
#if defined(SL_PLATFORM_CONSOLE)
    const uint32_t min_main_memory = 64u << 10;
#else
    const uint32_t min_main_memory = SL_DSDK_MAIN_MEMORY_DEFAULT;
#endif
    if (d.main_memory_size < min_main_memory || d.main_memory_size > (64u << 20) ||
        d.aram_size > SL_DSDK_ARAM_DEFAULT || d.tv_format > 5)
        return SL_ERROR_INVALID_ARGUMENT;
    kept = d;
    started = 1;
    return SL_OK;
}

void sl_dolphin_sdk_shutdown(void) {
    sl_dsdk_dsp_shutdown();
    sl_dsdk_ai_shutdown();
    sl_dsdk_ar_shutdown();
    sl_dsdk_gba_shutdown();
    sl_dsdk_exi_shutdown();
    sl_dsdk_si_shutdown();
    sl_dsdk_pad_shutdown();
    sl_dsdk_vi_shutdown();
    sl_dsdk_card_shutdown();
    sl_dsdk_dvd_shutdown();
    sl_dsdk_os_alloc_shutdown();
    sl_dsdk_os_shutdown();
    started = 0;
    have_dsp = 0;
}

sl_result sl_dolphin_sdk_set_dsp(const sl_dolphin_sdk_dsp* microcode) {
    sl_dolphin_sdk_dsp scratch;
    if (microcode && !(microcode = SL_SIZED_READ(sl_dolphin_sdk_dsp, microcode, &scratch)))
        return SL_ERROR_INVALID_ARGUMENT;
    if (microcode) {
        dsp = *microcode;
        have_dsp = 1;
    } else {
        memset(&dsp, 0, sizeof dsp);
        have_dsp = 0;
    }
    return SL_OK;
}
