/**
 * The remote-crew viewport's two pane cards: the non-loopback card names the
 * crew and says why the pane cannot load, and the reconnect bar leaves the pane
 * in place and starts it over only when the person presses Reconnect.
 */
import { describe, it, expect, vi } from 'vitest'
import { fireEvent, screen } from '@testing-library/react'

import { renderWithProviders } from './helpers'
import { NonLoopbackCard, RelayMintErrorCard, RelayReconnectBar } from '../components/PaneRelayCards'
import { i18nT } from '../i18n/t'

describe('PaneRelayCards', () => {
  it('names the crew and why its pane needs a local address', () => {
    renderWithProviders(<NonLoopbackCard name="devbox" dragStrip={null} />)
    expect(screen.getByText('devbox')).toBeInTheDocument()
    expect(screen.getByText(i18nT('components.instancesViewport.pane_needs_loopback_origin'))).toBeInTheDocument()
    // The card names the setting that opens the pane here.
    expect(screen.getByText(/instances\.pane_relay/)).toBeInTheDocument()
  })

  it('shows a refused mint with its reason and a Retry', () => {
    const onRetry = vi.fn()
    renderWithProviders(
      <RelayMintErrorCard name="devbox" error="the remote crew runs another version" onRetry={onRetry} dragStrip={null} />,
    )
    expect(screen.getByText(i18nT('components.instancesViewport.relay_pane_unavailable'))).toBeInTheDocument()
    expect(screen.getByTestId('instances-viewport-relay-mint-error')).toHaveTextContent('the remote crew runs another version')
    fireEvent.click(screen.getByRole('button', { name: i18nT('components.instancesViewport.relay_pane_retry') }))
    expect(onRetry).toHaveBeenCalledTimes(1)
    expect(screen.getByText(i18nT('components.askAgent.ask_the_agent'))).toBeInTheDocument()
  })

  it('reconnects only on the button', () => {
    const onReconnect = vi.fn()
    renderWithProviders(<RelayReconnectBar onReconnect={onReconnect} />)
    expect(screen.getByRole('status')).toHaveTextContent(i18nT('components.instancesViewport.relay_pane_expired'))
    expect(onReconnect).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: i18nT('components.instancesViewport.relay_pane_reconnect') }))
    expect(onReconnect).toHaveBeenCalledTimes(1)
  })
})
