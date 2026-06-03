import { useState } from 'react'
import { useStore } from './hooks/useStore'
import { AuthScreen } from './components/AuthScreen'
import { OnboardingScreen } from './components/OnboardingScreen'
import { ShopScreen } from './components/ShopScreen'
import { InventoryScreen } from './components/InventoryScreen'
import { AddScreen } from './components/AddScreen'
import { SettingsScreen } from './components/SettingsScreen'
import { TabBar, type Tab } from './components/TabBar'
import { Spinner } from './components/ui'

export default function App() {
  const { session, authReady, household, dataReady } = useStore()
  // Default landing is Shop — that's what they open in the aisle.
  const [tab, setTab] = useState<Tab>('shop')

  if (!authReady) {
    return (
      <div className="flex min-h-full items-center justify-center">
        <Spinner />
      </div>
    )
  }

  if (!session) return <AuthScreen />

  // Signed in but household not yet resolved.
  if (!dataReady) {
    return (
      <div className="flex min-h-full items-center justify-center">
        <Spinner label="Loading…" />
      </div>
    )
  }

  if (!household) return <OnboardingScreen />

  return (
    <div className="mx-auto min-h-full max-w-md pt-safe-top">
      <main className="pb-28">
        {tab === 'shop' && <ShopScreen />}
        {tab === 'inventory' && <InventoryScreen />}
        {tab === 'add' && <AddScreen />}
        {tab === 'settings' && <SettingsScreen />}
      </main>
      <TabBar active={tab} onChange={setTab} />
    </div>
  )
}
